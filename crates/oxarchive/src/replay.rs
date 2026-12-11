//! Bulk replay of L4 diffs over the 0xArchive WebSocket API.
//!
//! A replay sends the L4 checkpoint at or before the start of its window, then every diff after
//! that checkpoint up to the end of the window in batches, without waiting for a request per
//! batch. See <https://docs.0xarchive.io/websocket/replay.md>.

use std::{fmt, io, net::TcpStream, time::Duration};

use serde::Deserialize;
use tungstenite::{
    Message, WebSocket,
    client::IntoClientRequest,
    http::{HeaderValue, header::AUTHORIZATION},
    stream::MaybeTlsStream,
};

use crate::{
    client::{API_VERSION, TimeWindow},
    credential::Credential,
    error::{Error, TransportError},
    models::L4Diff,
};

/// Production WebSocket origin and path.
pub const WEBSOCKET_URL: &str = "wss://api.0xarchive.io/ws";

/// Path recorded as the route of a replayed data file.
pub const WEBSOCKET_PATH: &str = "/ws";

/// Channel of the L4 diffs.
pub const L4_DIFFS_CHANNEL: &str = "l4_diffs";

// The start snapshot takes a few seconds and batches then follow without pause; a socket silent
// for this long has stopped
const READ_TIMEOUT: Duration = Duration::from_secs(60);

/// One open WebSocket connection.
pub trait Socket: Send {
    /// Sends a text message.
    ///
    /// # Errors
    ///
    /// Returns an error if the message cannot be written.
    fn send(&mut self, text: &str) -> Result<(), TransportError>;

    /// Returns the next text or binary message as text, answering pings on the way.
    ///
    /// # Errors
    ///
    /// Returns an error if the connection closes, fails or stays silent too long.
    fn recv(&mut self) -> Result<String, TransportError>;
}

/// Opens WebSocket connections on behalf of a [`Replayer`].
pub trait Connector: Send + Sync {
    /// Opens a connection to `url` with `authorization` as its `Authorization` header.
    ///
    /// # Errors
    ///
    /// Returns an error if the connection or the handshake fails, including a refused handshake.
    fn connect(&self, url: &str, authorization: &str) -> Result<Box<dyn Socket>, TransportError>;
}

/// [`Connector`] over `tungstenite` with rustls.
#[derive(Clone, Copy, Debug, Default)]
pub struct TungsteniteConnector;

struct TungsteniteSocket(WebSocket<MaybeTlsStream<TcpStream>>);

impl Connector for TungsteniteConnector {
    fn connect(&self, url: &str, authorization: &str) -> Result<Box<dyn Socket>, TransportError> {
        let mut request = url.into_client_request()?;
        request
            .headers_mut()
            .insert(AUTHORIZATION, HeaderValue::from_str(authorization)?);
        let (socket, _) = tungstenite::connect(request)?;
        let stream = match socket.get_ref() {
            MaybeTlsStream::Plain(stream) => stream,
            MaybeTlsStream::Rustls(stream) => stream.get_ref(),
            _ => return Err("unsupported WebSocket stream".into()),
        };
        stream.set_read_timeout(Some(READ_TIMEOUT))?;
        Ok(Box::new(TungsteniteSocket(socket)))
    }
}

impl Socket for TungsteniteSocket {
    fn send(&mut self, text: &str) -> Result<(), TransportError> {
        Ok(self.0.send(Message::text(text))?)
    }

    fn recv(&mut self) -> Result<String, TransportError> {
        loop {
            match self.0.read()? {
                Message::Text(text) => return Ok(text.as_str().to_owned()),
                Message::Binary(bytes) => return Ok(String::from_utf8(bytes.to_vec())?),
                Message::Close(frame) => {
                    let reason = frame.map_or_else(String::new, |frame| frame.to_string());
                    return Err(io::Error::other(format!("connection closed {reason}")).into());
                }
                Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => {}
            }
        }
    }
}

/// Client for WebSocket replays of L4 diffs.
pub struct Replayer {
    connector: Box<dyn Connector>,
    credential: Credential,
    url: String,
}

impl fmt::Debug for Replayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Replayer")
            .field("url", &self.url)
            .finish_non_exhaustive()
    }
}

/// One message the replay is billed for.
#[derive(Debug)]
pub enum Delivery {
    /// The start snapshot, which is not kept.
    Snapshot,
    /// Diffs of a batch that lie inside the window, in delivery order; possibly none.
    Diffs(Vec<L4Diff>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ServerMessage {
    ReplayStarted,
    L4Snapshot,
    L4Batch {
        data: Vec<L4Diff>,
    },
    ReplayCompleted,
    GapDetected,
    Error {
        #[serde(default)]
        error_code: String,
        #[serde(default)]
        message: String,
    },
    #[serde(other)]
    Other,
}

impl Replayer {
    /// Creates a replayer for the production API.
    #[must_use]
    pub fn new(credential: Credential) -> Self {
        Self::with_connector(Box::new(TungsteniteConnector), credential)
    }

    /// Creates a replayer that opens its connections through `connector`.
    #[must_use]
    pub fn with_connector(connector: Box<dyn Connector>, credential: Credential) -> Self {
        Self {
            connector,
            credential,
            url: format!("{WEBSOCKET_URL}?version={API_VERSION}"),
        }
    }

    /// Replays the L4 diffs of `symbol` over `window` on one new connection, passing each
    /// billed message to `on_delivery` as it arrives.
    ///
    /// Diffs before the window, which roll the start checkpoint forward, are dropped.
    ///
    /// # Errors
    ///
    /// Returns an error if the connection fails, the server reports an error or a gap, a
    /// message cannot be decoded, a diff lies after the window or before the diff ahead of it,
    /// or `on_delivery` fails.
    pub fn replay(
        &self,
        symbol: &str,
        window: TimeWindow,
        on_delivery: &mut dyn FnMut(Delivery) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let authorization = format!("Bearer {}", self.credential.expose());
        let mut socket = self
            .connector
            .connect(&self.url, &authorization)
            .map_err(Error::Transport)?;
        let command = serde_json::json!({
            "op": "replay",
            "channel": L4_DIFFS_CHANNEL,
            "symbol": symbol,
            "start": window.start_ms,
            "end": window.end_ms,
        });
        socket
            .send(&command.to_string())
            .map_err(Error::Transport)?;

        let protocol = |reason| Error::Protocol {
            path: WEBSOCKET_PATH.to_owned(),
            reason,
            request_id: String::new(),
        };
        let mut last = (i64::MIN, 0_u64);
        loop {
            let text = socket.recv().map_err(Error::Transport)?;
            let message: ServerMessage =
                serde_json::from_str(&text).map_err(|e| Error::Decode {
                    path: WEBSOCKET_PATH.to_owned(),
                    source: e,
                })?;
            match message {
                ServerMessage::ReplayStarted | ServerMessage::Other => {}
                ServerMessage::L4Snapshot => on_delivery(Delivery::Snapshot)?,
                ServerMessage::L4Batch { data } => {
                    let mut diffs = Vec::with_capacity(data.len());
                    for diff in data {
                        let key = (diff.ts_ms, diff.block_number);
                        if key.0 < last.0 || key.1 < last.1 {
                            return Err(protocol("diff before the diff ahead of it"));
                        }
                        last = key;
                        if diff.ts_ms > window.end_ms {
                            return Err(protocol("record outside the requested window"));
                        }
                        if diff.ts_ms >= window.start_ms {
                            diffs.push(diff);
                        }
                    }
                    on_delivery(Delivery::Diffs(diffs))?;
                }
                ServerMessage::ReplayCompleted => return Ok(()),
                ServerMessage::GapDetected => return Err(protocol("the server reported a gap")),
                ServerMessage::Error {
                    error_code,
                    message,
                } => {
                    return Err(Error::Replay {
                        code: error_code,
                        message,
                    });
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use std::{collections::VecDeque, sync::Mutex};

    use super::*;

    type Script = Result<Vec<String>, String>;

    /// Connector whose connections play scripted messages, one script per connection, and
    /// record the commands sent to them.
    #[derive(Debug, Default)]
    pub(crate) struct FakeConnector {
        scripts: Mutex<VecDeque<Script>>,
        sent: std::sync::Arc<Mutex<Vec<String>>>,
    }

    struct FakeSocket {
        messages: VecDeque<String>,
        sent: std::sync::Arc<Mutex<Vec<String>>>,
    }

    impl FakeConnector {
        /// Adds a connection that delivers `messages` and then fails as a dropped connection.
        pub(crate) fn connection(self, messages: &[String]) -> Self {
            self.scripts
                .lock()
                .unwrap()
                .push_back(Ok(messages.to_vec()));
            self
        }

        /// Adds a connection attempt that fails with `message`.
        pub(crate) fn refuse(self, message: &str) -> Self {
            self.scripts
                .lock()
                .unwrap()
                .push_back(Err(message.to_owned()));
            self
        }

        pub(crate) fn sent(&self) -> std::sync::Arc<Mutex<Vec<String>>> {
            self.sent.clone()
        }
    }

    impl Connector for FakeConnector {
        fn connect(
            &self,
            _url: &str,
            _authorization: &str,
        ) -> Result<Box<dyn Socket>, TransportError> {
            match self.scripts.lock().unwrap().pop_front() {
                Some(Ok(messages)) => Ok(Box::new(FakeSocket {
                    messages: messages.into(),
                    sent: self.sent.clone(),
                })),
                Some(Err(message)) => Err(message.into()),
                None => Err("no scripted connection left".into()),
            }
        }
    }

    impl Socket for FakeSocket {
        fn send(&mut self, text: &str) -> Result<(), TransportError> {
            self.sent.lock().unwrap().push(text.to_owned());
            Ok(())
        }

        fn recv(&mut self) -> Result<String, TransportError> {
            self.messages
                .pop_front()
                .ok_or_else(|| "connection dropped".into())
        }
    }

    /// An `l4_batch` message holding one new order per `(ts_ms, block_number)`.
    pub(crate) fn batch(diffs: &[(i64, u64)]) -> String {
        let data: Vec<serde_json::Value> = diffs
            .iter()
            .map(|(ts_ms, block_number)| {
                serde_json::json!({
                    "bn": block_number,
                    "coin": "BTC",
                    "dt": "new",
                    "exchange": "hl",
                    "oid": block_number + 1_000,
                    "px": 74387.0,
                    "side": "B",
                    "sz": 0.5,
                    "ts": ts_ms,
                    "user": "0x023a3d058020fb76cca98f01b3c48c8938a22355",
                })
            })
            .collect();
        serde_json::json!({"type": "l4_batch", "channel": "l4_diffs", "data": data}).to_string()
    }

    pub(crate) fn snapshot() -> String {
        serde_json::json!({
            "type": "l4_snapshot",
            "channel": "l4_diffs",
            "last_block_number": 99,
            "data": {"bids": [], "asks": []},
        })
        .to_string()
    }

    pub(crate) fn started() -> String {
        r#"{"type":"replay_started","channel":"l4_diffs","symbol":"BTC"}"#.to_owned()
    }

    pub(crate) fn completed() -> String {
        r#"{"type":"replay_completed","channel":"l4_diffs","symbol":"BTC"}"#.to_owned()
    }

    pub(crate) fn replayer(connector: FakeConnector) -> Replayer {
        Replayer::with_connector(Box::new(connector), Credential::new("test-key").unwrap())
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{testing::*, *};

    const START_MS: i64 = 1_794_322_800_000;

    fn window() -> TimeWindow {
        TimeWindow {
            start_ms: START_MS,
            end_ms: START_MS + 999,
        }
    }

    fn collect(replayer: &Replayer) -> Result<(u32, Vec<(i64, u64)>), Error> {
        let (mut snapshots, mut diffs) = (0, Vec::new());
        replayer.replay("BTC", window(), &mut |delivery| {
            match delivery {
                Delivery::Snapshot => snapshots += 1,
                Delivery::Diffs(batch) => {
                    diffs.extend(batch.iter().map(|diff| (diff.ts_ms, diff.block_number)));
                }
            }
            Ok(())
        })?;
        Ok((snapshots, diffs))
    }

    #[rstest]
    fn test_replay_sends_one_command_and_keeps_the_diffs_inside_the_window() {
        let connector = FakeConnector::default().connection(&[
            started(),
            snapshot(),
            batch(&[(START_MS - 5, 100), (START_MS, 101)]),
            batch(&[(START_MS + 999, 102)]),
            completed(),
        ]);
        let sent = connector.sent();

        let (snapshots, diffs) = collect(&replayer(connector)).unwrap();

        assert_eq!(snapshots, 1);
        assert_eq!(diffs, [(START_MS, 101), (START_MS + 999, 102)]);
        let command: serde_json::Value = serde_json::from_str(&sent.lock().unwrap()[0]).unwrap();
        assert_eq!(
            command,
            serde_json::json!({
                "op": "replay",
                "channel": "l4_diffs",
                "symbol": "BTC",
                "start": START_MS,
                "end": START_MS + 999,
            })
        );
    }

    #[rstest]
    fn test_replay_diff_decodes_every_field() {
        let message = r#"{"type":"l4_batch","data":[{"bn":1217925271,"coin":"BTC","dt":"new",
            "exchange":"hl","insertBefore":602210620304,"oid":602210623695,"px":73970.0,
            "side":"A","sz":0.05406,"ts":1794441600272,
            "user":"0xd90647646547bacb7eb3a5af3023767fe4d9ec1c"}]}"#;

        let ServerMessage::L4Batch { data } = serde_json::from_str(message).unwrap() else {
            panic!("not decoded as a batch");
        };

        assert_eq!(
            data[0],
            L4Diff {
                ts_ms: 1_794_441_600_272,
                block_number: 1_217_925_271,
                oid: 602_210_623_695,
                user_address: "0xd90647646547bacb7eb3a5af3023767fe4d9ec1c".to_owned(),
                coin: "BTC".to_owned(),
                side: crate::models::Side::Ask,
                price: 73970.0,
                diff_type: crate::models::DiffType::New,
                new_size: Some(0.05406),
                insert_before: Some(602_210_620_304),
            }
        );
    }

    #[rstest]
    #[case(batch(&[(START_MS + 1_000, 100)]), "record outside the requested window")]
    #[case(batch(&[(START_MS, 101), (START_MS, 100)]), "diff before the diff ahead of it")]
    #[case(r#"{"type":"gap_detected","gap_start":1,"gap_end":2}"#.to_owned(), "the server reported a gap")]
    fn test_replay_that_breaks_the_contract_fails(#[case] message: String, #[case] expected: &str) {
        let connector = FakeConnector::default().connection(&[started(), message, completed()]);

        let result = collect(&replayer(connector));

        assert!(matches!(result, Err(Error::Protocol { reason, .. }) if reason == expected));
    }

    #[rstest]
    fn test_server_error_and_dropped_connection_fail() {
        let error = r#"{"type":"error","error_code":"conflict","message":"A replay is already in progress"}"#;
        let connector = FakeConnector::default()
            .connection(&[error.to_owned()])
            .connection(&[started(), snapshot()]);
        let replayer = replayer(connector);

        let refused = collect(&replayer);
        let dropped = collect(&replayer);

        assert!(matches!(refused, Err(Error::Replay { code, .. }) if code == "conflict"));
        assert!(matches!(dropped, Err(Error::Transport(_))));
    }
}
