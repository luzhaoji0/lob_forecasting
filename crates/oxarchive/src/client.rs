//! Blocking client for the 0xArchive REST API.

use std::{fmt::Write as _, ops::Range, thread, time::Duration};

use serde::Deserialize;

use crate::{
    credential::Credential,
    error::{Error, TransportError},
    models::{PagedRow, Usage},
};

/// Production API origin.
pub const BASE_URL: &str = "https://api.0xarchive.io";

/// API version requested with every call, sent as the `0xArchive-Version` header.
pub const API_VERSION: &str = "2026-10-01";

const USAGE_PATH: &str = "/v1/account/usage";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);

// A page starts arriving within about a second, but some requests are never answered; they are
// abandoned and retried after this wait instead of holding a worker for `REQUEST_TIMEOUT`
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(10);

// A full L4 checkpoint is about 12 MiB of JSON and a full page of trades about 24 MiB
const MAX_BODY_BYTES: u64 = 256 * 1024 * 1024;

/// HTTP status codes of a response that carries what was asked for.
const SUCCESS_STATUSES: Range<u16> = 200..300;

/// HTTP status code of a request refused by a rate limit or a spent credit allowance.
const TOO_MANY_REQUESTS_STATUS: u16 = 429;

/// HTTP status codes of a failure on the server's side.
const SERVER_ERROR_STATUSES: Range<u16> = 500..600;

/// Characters of an error body that is not the API's JSON kept in the error message.
const UNRECOGNIZED_BODY_CHARS: usize = 200;

/// Doublings after which the delay between attempts no longer grows.
const MAX_BACKOFF_DOUBLINGS: u32 = 16;

/// An HTTP response with its body fully read.
#[derive(Clone, Debug)]
pub struct HttpResponse {
    /// Status code.
    pub status: u16,
    /// Header names and values, in the order received.
    pub headers: Vec<(String, String)>,
    /// Decompressed body.
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Returns the first value of the header `name`, compared case-insensitively.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(candidate, _)| candidate.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

/// Performs HTTP GET requests on behalf of a [`Client`].
pub trait Transport: Send + Sync {
    /// Sends a GET request and reads the whole response, whatever its status.
    ///
    /// # Errors
    ///
    /// Returns an error if no complete response was received.
    fn get(&self, url: &str, headers: &[(&str, &str)]) -> Result<HttpResponse, TransportError>;
}

/// [`Transport`] over a pooled `ureq` agent.
#[derive(Clone, Debug)]
pub struct UreqTransport {
    agent: ureq::Agent,
}

impl UreqTransport {
    /// Creates a transport whose requests time out after `timeout`, connection to last byte, or
    /// after `response_timeout` from the request being sent to the response headers arriving.
    #[must_use]
    pub fn new(timeout: Duration, response_timeout: Duration) -> Self {
        let config = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(timeout))
            .timeout_recv_response(Some(response_timeout))
            .build();
        Self {
            agent: config.into(),
        }
    }
}

impl Transport for UreqTransport {
    fn get(&self, url: &str, headers: &[(&str, &str)]) -> Result<HttpResponse, TransportError> {
        let mut request = self.agent.get(url);
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        let mut response = request.call()?;
        let status = response.status().as_u16();
        let headers = response
            .headers()
            .iter()
            .filter_map(|(name, value)| {
                Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
            })
            .collect();
        let body = response
            .body_mut()
            .with_config()
            .limit(MAX_BODY_BYTES)
            .read_to_vec()?;
        Ok(HttpResponse {
            status,
            headers,
            body,
        })
    }
}

/// How often and how long the client waits before repeating a failed request.
///
/// Rate limits, server errors and transport failures are retried. When the server names a wait,
/// that wait is used; otherwise the delay doubles from `base_delay` up to `max_delay`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetryPolicy {
    /// Total number of attempts, including the first.
    pub max_attempts: u32,
    /// Delay before the second attempt.
    pub base_delay: Duration,
    /// Upper bound of the doubling delay.
    pub max_delay: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 6,
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(30),
        }
    }
}

impl RetryPolicy {
    pub(crate) fn backoff(&self, attempt: u32) -> Duration {
        let doublings = attempt.saturating_sub(1).min(MAX_BACKOFF_DOUBLINGS);
        self.base_delay
            .saturating_mul(1 << doublings)
            .min(self.max_delay)
    }
}

/// A closed time range in Unix milliseconds.
///
/// The API treats both bounds as inclusive, so adjacent windows must not share a millisecond.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TimeWindow {
    /// First millisecond of the range.
    pub start_ms: i64,
    /// Last millisecond of the range.
    pub end_ms: i64,
}

/// Parameters of one page request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageQuery<'a> {
    /// Time range to read.
    pub window: TimeWindow,
    /// `next_cursor` of the previous page; `None` for the first page.
    pub cursor: Option<&'a str>,
    /// Maximum number of records to return.
    pub limit: u32,
}

/// Account credit counters reported in response headers.
///
/// The counters cover the whole account and can lag the request that carried them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreditStatus {
    /// Credit allowance of the current period.
    pub limit: u64,
    /// Credits used in the current period.
    pub used: u64,
    /// Credits left in the current period.
    pub remaining: u64,
    /// Time the period resets, in Unix seconds.
    pub reset_ts_s: i64,
}

impl CreditStatus {
    fn from_headers(response: &HttpResponse) -> Option<Self> {
        Some(Self {
            limit: response.header("x-credits-limit")?.parse().ok()?,
            used: response.header("x-credits-used")?.parse().ok()?,
            remaining: response.header("x-credits-remaining")?.parse().ok()?,
            reset_ts_s: response.header("x-credits-reset")?.parse().ok()?,
        })
    }
}

/// One page of records.
#[derive(Clone, Debug, PartialEq)]
pub struct Page<R> {
    /// Records in the order served.
    pub rows: Vec<R>,
    /// Cursor of the next page; `None` on the last page.
    pub next_cursor: Option<String>,
    /// Request identifier to quote to vendor support.
    pub request_id: String,
    /// Credit counters from the response headers, when present.
    pub credits: Option<CreditStatus>,
}

impl<R: PagedRow> Page<R> {
    /// Returns the credits the page costs: `max(1, ceil(records / records per credit))`.
    ///
    /// A checkpoint counts as one record, whatever the number of orders it holds.
    #[must_use]
    pub fn billed_credits(&self) -> u64 {
        (self.rows.len() as u64).div_ceil(R::ROWS_PER_CREDIT).max(1)
    }
}

/// Blocking 0xArchive client with bounded retries.
#[derive(Debug)]
pub struct Client<T = UreqTransport> {
    transport: T,
    credential: Credential,
    base_url: String,
    retry: RetryPolicy,
    sleep: fn(Duration),
}

impl Client<UreqTransport> {
    /// Creates a client for the production API.
    #[must_use]
    pub fn new(credential: Credential) -> Self {
        Self::with_transport(
            UreqTransport::new(REQUEST_TIMEOUT, RESPONSE_TIMEOUT),
            credential,
        )
    }
}

impl<T: Transport> Client<T> {
    /// Creates a client that sends its requests through `transport`.
    #[must_use]
    pub fn with_transport(transport: T, credential: Credential) -> Self {
        Self {
            transport,
            credential,
            base_url: BASE_URL.to_owned(),
            retry: RetryPolicy::default(),
            sleep: thread::sleep,
        }
    }

    /// Replaces the retry policy.
    #[must_use]
    pub fn with_retry(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_sleep(mut self, sleep: fn(Duration)) -> Self {
        self.sleep = sleep;
        self
    }

    /// Fetches the account's credit and request totals. The call is not metered.
    ///
    /// # Errors
    ///
    /// Returns an error if the request fails or the response cannot be decoded.
    pub fn usage(&self) -> Result<Usage, Error> {
        let response = self.send(USAGE_PATH)?;
        serde_json::from_slice(&response.body).map_err(|e| Error::Decode {
            path: USAGE_PATH.to_owned(),
            source: e,
        })
    }

    /// Fetches one page of `R` records for `symbol`.
    ///
    /// # Errors
    ///
    /// Returns an error if the request fails after retries, the API rejects it, the body cannot
    /// be decoded as `R`, or the paging metadata is inconsistent.
    pub fn page<R: PagedRow>(&self, symbol: &str, query: &PageQuery<'_>) -> Result<Page<R>, Error> {
        let path = R::ROUTE.replace("{symbol}", &percent_encode(symbol));
        let mut target = format!(
            "{path}?start={}&end={}&limit={}",
            query.window.start_ms, query.window.end_ms, query.limit
        );
        if let Some(cursor) = query.cursor {
            target.push_str("&cursor=");
            target.push_str(&percent_encode(cursor));
        }

        let response = self.send(&target)?;
        let envelope: Envelope<R> = match serde_json::from_slice(&response.body) {
            Ok(envelope) => envelope,
            Err(e) => return Err(Error::Decode { path, source: e }),
        };
        let Meta {
            count,
            has_more,
            next_cursor,
            request_id,
        } = envelope.meta;
        let protocol = |reason, request_id| Error::Protocol {
            path: path.clone(),
            reason,
            request_id,
        };
        if count != envelope.data.len() as u64 {
            return Err(protocol(
                "meta.count differs from the number of records",
                request_id,
            ));
        }
        let next_cursor = match (has_more, next_cursor) {
            (true, Some(cursor)) => Some(cursor),
            (true, None) => {
                return Err(protocol("has_more is set without next_cursor", request_id));
            }
            (false, _) => None,
        };

        Ok(Page {
            rows: envelope.data,
            next_cursor,
            request_id,
            credits: CreditStatus::from_headers(&response),
        })
    }

    fn send(&self, target: &str) -> Result<HttpResponse, Error> {
        let url = format!("{}{target}", self.base_url);
        let headers = [
            ("X-API-Key", self.credential.expose()),
            ("0xArchive-Version", API_VERSION),
        ];
        let mut attempt = 1;
        loop {
            let (error, wait) = match self.transport.get(&url, &headers) {
                Ok(response) if SUCCESS_STATUSES.contains(&response.status) => return Ok(response),
                Ok(response) => match classify(&response) {
                    Failure::Fatal(e) => return Err(e),
                    Failure::Retryable(e, wait) => (e, wait),
                },
                Err(e) => (Error::Transport(e), None),
            };
            if attempt >= self.retry.max_attempts {
                return Err(Error::RetriesExhausted {
                    attempts: attempt,
                    last: Box::new(error),
                });
            }
            (self.sleep)(wait.unwrap_or_else(|| self.retry.backoff(attempt)));
            attempt += 1;
        }
    }
}

#[derive(Deserialize)]
struct Envelope<R> {
    data: Vec<R>,
    meta: Meta,
}

#[derive(Deserialize)]
struct Meta {
    count: u64,
    has_more: bool,
    #[serde(default)]
    next_cursor: Option<String>,
    request_id: String,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct ErrorBody {
    error_code: String,
    error: String,
    request_id: String,
    credits_used: u64,
    credits_limit: u64,
    retry_after: Option<f64>,
}

enum Failure {
    Fatal(Error),
    Retryable(Error, Option<Duration>),
}

// Retry rules: https://docs.0xarchive.io/rate-limits#when-you-reach-a-limit
fn classify(response: &HttpResponse) -> Failure {
    let status = response.status;
    let body = serde_json::from_slice::<ErrorBody>(&response.body).unwrap_or_else(|_| ErrorBody {
        error_code: "unrecognized_body".to_owned(),
        error: String::from_utf8_lossy(&response.body)
            .chars()
            .take(UNRECOGNIZED_BODY_CHARS)
            .collect(),
        ..ErrorBody::default()
    });
    let request_id = if body.request_id.is_empty() {
        response
            .header("x-request-id")
            .unwrap_or_default()
            .to_owned()
    } else {
        body.request_id
    };

    if status == TOO_MANY_REQUESTS_STATUS && body.error_code == "insufficient_credits" {
        return Failure::Fatal(Error::InsufficientCredits {
            used: body.credits_used,
            limit: body.credits_limit,
            request_id,
        });
    }

    let error = Error::Api {
        status,
        code: body.error_code,
        message: body.error,
        request_id,
    };
    let header_wait = response
        .header("retry-after")
        .and_then(|value| value.parse::<f64>().ok());
    if status == TOO_MANY_REQUESTS_STATUS {
        Failure::Retryable(error, seconds(body.retry_after.or(header_wait)))
    } else if SERVER_ERROR_STATUSES.contains(&status) {
        Failure::Retryable(error, seconds(header_wait))
    } else {
        Failure::Fatal(error)
    }
}

fn seconds(value: Option<f64>) -> Option<Duration> {
    value.and_then(|value| Duration::try_from_secs_f64(value).ok())
}

fn percent_encode(value: &str) -> String {
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            encoded.push(char::from(byte));
        } else {
            // Writing to a String cannot fail
            let _ = write!(encoded, "%{byte:02X}");
        }
    }
    encoded
}

#[cfg(test)]
pub(crate) mod testing {
    use std::{collections::VecDeque, sync::Mutex};

    use super::*;

    type RecordedRequest = (String, Vec<(String, String)>);

    /// Transport that replays scripted responses and records the requests it receives.
    #[derive(Debug, Default)]
    pub(crate) struct FakeTransport {
        responses: Mutex<VecDeque<Result<HttpResponse, String>>>,
        requests: Mutex<Vec<RecordedRequest>>,
    }

    impl FakeTransport {
        pub(crate) fn respond(self, status: u16, body: &str) -> Self {
            self.respond_with_headers(status, &[], body)
        }

        pub(crate) fn respond_with_headers(
            self,
            status: u16,
            headers: &[(&str, &str)],
            body: &str,
        ) -> Self {
            let headers = headers
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()));
            let response = HttpResponse {
                status,
                headers: headers.collect(),
                body: body.as_bytes().to_vec(),
            };
            self.responses.lock().unwrap().push_back(Ok(response));
            self
        }

        pub(crate) fn fail(self, message: &str) -> Self {
            self.responses
                .lock()
                .unwrap()
                .push_back(Err(message.to_owned()));
            self
        }

        pub(crate) fn urls(&self) -> Vec<String> {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .map(|(url, _)| url.clone())
                .collect()
        }

        pub(crate) fn headers(&self, index: usize) -> Vec<(String, String)> {
            self.requests.lock().unwrap()[index].1.clone()
        }
    }

    impl Transport for &FakeTransport {
        fn get(&self, url: &str, headers: &[(&str, &str)]) -> Result<HttpResponse, TransportError> {
            let headers = headers
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()));
            self.requests
                .lock()
                .unwrap()
                .push((url.to_owned(), headers.collect()));
            let scripted = self.responses.lock().unwrap().pop_front();
            scripted
                .expect("no scripted response left")
                .map_err(Into::into)
        }
    }

    pub(crate) fn client(transport: &FakeTransport) -> Client<&FakeTransport> {
        let credential = Credential::new("0xa_test_key").unwrap();
        Client::with_transport(transport, credential).with_sleep(|_| {})
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use rstest::rstest;

    use super::{testing::*, *};
    use crate::models::{FundingRate, L4Checkpoint, OpenInterest, Trade};

    const TRADES: &str = include_str!("../test_data/trades_page.json");
    const OPEN_INTEREST: &str = include_str!("../test_data/open_interest_page.json");
    const RATE_LIMITED: &str = include_str!("../test_data/error_rate_limited.json");
    const WINDOW: TimeWindow = TimeWindow {
        start_ms: 1_794_322_800_000,
        end_ms: 1_794_326_399_999,
    };
    const FIRST_PAGE: PageQuery<'_> = PageQuery {
        window: WINDOW,
        cursor: None,
        limit: 10_000,
    };

    thread_local! {
        static SLEEPS: RefCell<Vec<Duration>> = const { RefCell::new(Vec::new()) };
    }

    fn record_sleep(duration: Duration) {
        SLEEPS.with_borrow_mut(|sleeps| sleeps.push(duration));
    }

    fn recorded_sleeps() -> Vec<Duration> {
        SLEEPS.with_borrow(Clone::clone)
    }

    #[rstest]
    fn test_page_sends_key_version_and_window() {
        let transport = FakeTransport::default().respond(200, TRADES);

        client(&transport)
            .page::<Trade>("BTC", &FIRST_PAGE)
            .unwrap();

        assert_eq!(
            transport.urls(),
            ["https://api.0xarchive.io/v1/hyperliquid/trades/BTC\
              ?start=1794322800000&end=1794326399999&limit=10000"]
        );
        assert_eq!(
            transport.headers(0),
            [
                ("X-API-Key".to_owned(), "0xa_test_key".to_owned()),
                ("0xArchive-Version".to_owned(), "2026-10-01".to_owned()),
            ]
        );
    }

    #[rstest]
    fn test_page_encodes_symbol_and_cursor() {
        let transport = FakeTransport::default().respond(200, TRADES);
        let query = PageQuery {
            cursor: Some("a+b/c=="),
            ..FIRST_PAGE
        };

        client(&transport)
            .page::<Trade>("xyz:TSLA", &query)
            .unwrap();

        assert_eq!(
            transport.urls(),
            ["https://api.0xarchive.io/v1/hyperliquid/trades/xyz%3ATSLA\
              ?start=1794322800000&end=1794326399999&limit=10000&cursor=a%2Bb%2Fc%3D%3D"]
        );
    }

    #[rstest]
    #[case::l4_checkpoints("/v1/hyperliquid/orderbook/BTC/l4/history", L4Checkpoint::ROUTE)]
    #[case::trades("/v1/hyperliquid/trades/BTC", Trade::ROUTE)]
    #[case::funding("/v1/hyperliquid/funding/BTC", FundingRate::ROUTE)]
    #[case::open_interest("/v1/hyperliquid/openinterest/BTC", OpenInterest::ROUTE)]
    fn test_route_template_expands_to_path(#[case] path: &str, #[case] route: &str) {
        assert_eq!(route.replace("{symbol}", "BTC"), path);
    }

    #[rstest]
    fn test_page_returns_rows_cursor_and_credits() {
        let headers = [
            ("x-credits-limit", "150000"),
            ("X-Credits-Used", "70"),
            ("x-credits-remaining", "149930"),
            ("x-credits-reset", "1798761600"),
        ];
        let transport = FakeTransport::default().respond_with_headers(200, &headers, TRADES);

        let page = client(&transport)
            .page::<Trade>("BTC", &FIRST_PAGE)
            .unwrap();

        assert_eq!(page.rows.len(), 3);
        assert_eq!(page.next_cursor.as_deref(), Some("cursor-2"));
        assert_eq!(page.request_id, "68dd5180-f790-4a49-a73d-6218fddc80cf");
        assert_eq!(
            page.credits,
            Some(CreditStatus {
                limit: 150_000,
                used: 70,
                remaining: 149_930,
                reset_ts_s: 1_798_761_600
            })
        );
        assert_eq!(page.billed_credits(), 1);
    }

    #[rstest]
    fn test_last_page_has_no_cursor() {
        let transport = FakeTransport::default().respond(200, OPEN_INTEREST);

        let page = client(&transport)
            .page::<OpenInterest>("BTC", &FIRST_PAGE)
            .unwrap();

        assert_eq!(page.rows.len(), 2);
        assert_eq!(page.next_cursor, None);
        assert_eq!(page.credits, None);
    }

    #[rstest]
    #[case(1, 1)]
    #[case(1_000, 1)]
    #[case(1_001, 2)]
    #[case(50_000, 50)]
    fn test_billed_credits_round_up_per_page(#[case] rows: usize, #[case] credits: u64) {
        let row = serde_json::from_str::<Envelope<Trade>>(TRADES)
            .unwrap()
            .data
            .swap_remove(0);
        let page = Page {
            rows: vec![row; rows],
            next_cursor: None,
            request_id: String::new(),
            credits: None,
        };

        assert_eq!(page.billed_credits(), credits);
    }

    #[rstest]
    fn test_empty_page_bills_one_credit() {
        let page = Page::<Trade> {
            rows: Vec::new(),
            next_cursor: None,
            request_id: String::new(),
            credits: None,
        };

        assert_eq!(page.billed_credits(), 1);
    }

    #[rstest]
    fn test_count_mismatch_is_a_protocol_error() {
        let body = TRADES.replace("\"count\": 3", "\"count\": 4");
        let transport = FakeTransport::default().respond(200, &body);

        let error = client(&transport)
            .page::<Trade>("BTC", &FIRST_PAGE)
            .unwrap_err();

        assert!(matches!(
            error,
            Error::Protocol {
                reason: "meta.count differs from the number of records",
                ..
            }
        ));
    }

    #[rstest]
    fn test_has_more_without_cursor_is_a_protocol_error() {
        let body = TRADES.replace("\"next_cursor\": \"cursor-2\",", "");
        let transport = FakeTransport::default().respond(200, &body);

        let error = client(&transport)
            .page::<Trade>("BTC", &FIRST_PAGE)
            .unwrap_err();

        assert!(matches!(
            error,
            Error::Protocol {
                reason: "has_more is set without next_cursor",
                ..
            }
        ));
    }

    #[rstest]
    fn test_unexpected_record_shape_is_a_decode_error() {
        let transport = FakeTransport::default().respond(200, TRADES);

        let error = client(&transport)
            .page::<OpenInterest>("BTC", &FIRST_PAGE)
            .unwrap_err();

        assert!(
            matches!(error, Error::Decode { path, .. } if path == "/v1/hyperliquid/openinterest/BTC")
        );
    }

    #[rstest]
    fn test_rate_limit_waits_for_the_server_delay() {
        let transport = FakeTransport::default()
            .respond(429, RATE_LIMITED)
            .respond(200, TRADES);
        let client = client(&transport).with_sleep(record_sleep);

        let page = client.page::<Trade>("BTC", &FIRST_PAGE).unwrap();

        assert_eq!(page.rows.len(), 3);
        assert_eq!(recorded_sleeps(), [Duration::from_secs(2)]);
        assert_eq!(transport.urls().len(), 2);
    }

    #[rstest]
    fn test_unavailable_waits_for_the_retry_after_header() {
        let transport = FakeTransport::default()
            .respond_with_headers(503, &[("Retry-After", "7")], "upstream unavailable")
            .respond(200, TRADES);
        let client = client(&transport).with_sleep(record_sleep);

        client.page::<Trade>("BTC", &FIRST_PAGE).unwrap();

        assert_eq!(recorded_sleeps(), [Duration::from_secs(7)]);
    }

    #[rstest]
    fn test_transient_failures_back_off_exponentially_then_give_up() {
        let transport = FakeTransport::default()
            .fail("connection reset")
            .respond(500, "{}")
            .respond(502, "<html>bad gateway</html>")
            .fail("timed out");
        let retry = RetryPolicy {
            max_attempts: 4,
            base_delay: Duration::from_millis(100),
            max_delay: Duration::from_millis(250),
        };
        let client = client(&transport)
            .with_retry(retry)
            .with_sleep(record_sleep);

        let error = client.page::<Trade>("BTC", &FIRST_PAGE).unwrap_err();

        let Error::RetriesExhausted { attempts: 4, last } = error else {
            panic!("unexpected error: {error}");
        };
        assert!(matches!(*last, Error::Transport(_)));
        assert_eq!(
            recorded_sleeps(),
            [
                Duration::from_millis(100),
                Duration::from_millis(200),
                Duration::from_millis(250)
            ]
        );
    }

    #[rstest]
    fn test_insufficient_credits_fails_without_retry() {
        let body = include_str!("../test_data/error_insufficient_credits.json");
        let transport = FakeTransport::default().respond(429, body);

        let error = client(&transport)
            .page::<Trade>("BTC", &FIRST_PAGE)
            .unwrap_err();

        assert!(matches!(
            error,
            Error::InsufficientCredits {
                used: 50_000,
                limit: 50_000,
                ..
            }
        ));
        assert_eq!(transport.urls().len(), 1);
    }

    #[rstest]
    fn test_invalid_request_fails_without_retry() {
        let body = include_str!("../test_data/error_invalid_parameter.json");
        let transport = FakeTransport::default().respond(400, body);

        let error = client(&transport)
            .page::<Trade>("BTC", &FIRST_PAGE)
            .unwrap_err();

        assert_eq!(
            error.to_string(),
            "400 invalid_parameter: Failed to deserialize query string: limit: invalid digit \
             found in string (request 316ee553-2797-4ece-9acb-4ec51d474d27)"
        );
        assert_eq!(transport.urls().len(), 1);
    }

    #[rstest]
    fn test_unparsable_error_body_falls_back_to_the_request_id_header() {
        let transport = FakeTransport::default().respond_with_headers(
            404,
            &[("x-request-id", "abc-123")],
            "not found",
        );

        let error = client(&transport)
            .page::<Trade>("BTC", &FIRST_PAGE)
            .unwrap_err();

        assert_eq!(
            error.to_string(),
            "404 unrecognized_body: not found (request abc-123)"
        );
    }

    #[rstest]
    fn test_usage_decodes_account_totals() {
        let transport =
            FakeTransport::default().respond(200, include_str!("../test_data/usage.json"));

        let usage = client(&transport).usage().unwrap();

        assert_eq!(
            transport.urls(),
            ["https://api.0xarchive.io/v1/account/usage"]
        );
        assert_eq!(
            usage,
            Usage {
                period_month: "2026-12".to_owned(),
                credits_used: 64,
                credits_limit: 150_000,
                credits_remaining: 149_936,
                total_requests: 674,
                rps_limit: 15,
            }
        );
    }

    #[rstest]
    fn test_error_messages_never_contain_the_key() {
        let transport = FakeTransport::default().respond(401, "{\"error_code\":\"unauthorized\"}");
        let error = client(&transport).usage().unwrap_err();

        assert!(!format!("{error} {error:?}").contains("0xa_test_key"));
    }
}
