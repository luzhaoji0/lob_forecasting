This is a model training and research repo for lob forecasting

The pipeline is: vendor market data in `$HOME/data` -> Rust builds caches (book reconstruction,
features, labels) -> Python trains models (compact transformers in PyTorch, plus gradient-boosted
trees) -> models are exported to ONNX and usually quantized for low-latency inference.

## Organization

- Market data should be kept inside $HOME/data/ as it may be shared between other repos as well

```
Cargo.toml              Rust workspace: shared package fields, dependency versions, lints, profiles
crates/cli/             lob-forecasting-cli: the `lob` binary (vendor data pulls, verification,
                        preprocessing)
crates/core/            lob-forecasting-core: shared Rust library
crates/oxarchive/       lob-forecasting-oxarchive: 0xArchive REST client, Parquet files, manifests
crates/preprocess/      lob-forecasting-preprocess: event, feature and target arrays
crates/pyo3/            lob-forecasting-pyo3: the single PyO3 extension, built as lob_forecasting._lib
python/pyproject.toml   Python project (uv + maturin); its environment is python/.venv
python/lob_forecasting/ Python package
python/tests/           pytest suite
runs/                   training runs, one directory per run; git-ignored
.torchinductor_cache/   kernels compiled by training, reused across runs; git-ignored
data_manifests/         manifests of the vendor data under $HOME/data
data/preprocessed/      arrays built by `lob preprocess`; git-ignored
Makefile                every routine command; run `make help`
.github/workflows/      CI: the same hooks and tests that run locally
```

- A new Rust concern gets its own crate in `crates/<name>/`, named `lob-forecasting-<name>`.
  `crates/pyo3` stays the only crate that produces a Python extension.

## Rust and Python split

- Rust owns everything computationally expensive: any heavily looped computation, vendor data
  parsing, order book reconstruction, and feature, label and cache building.
- Python owns model definition, training, evaluation and export, written as vectorized tensor
  code.
- Do not optimize Python and do not write "fast" Python. No numba, Cython, multiprocessing pools
  or clever vectorization to rescue a per-event or per-row loop. If Python would loop over events,
  orders or rows, that code belongs in Rust.
- The two sides meet through files on disk (Rust CLIs write caches that Python loads) and, for
  in-process calls, through functions exported from `crates/pyo3`.

## Environment and commands

Run commands from the repository root through `make`; `make help` lists every target.

| Command | Purpose |
| --- | --- |
| `make install` | Fresh setup: sync `python/.venv` and build the PyO3 extension |
| `make build` | Rebuild the PyO3 extension (release) |
| `make build-cli` | Build the `lob` binary (release) at `target/release/lob` |
| `make format` | Format Rust and Python in place |
| `make lint` | Format check, clippy (`-D warnings`), ruff, ty |
| `make test` | Rust tests (nextest plus doc tests) and pytest |
| `make check` | `lint` + `test`; must pass before a change is called done |
| `make pre-commit` | Every hook on every file: `lint` plus typos, gitleaks and file hygiene |

| Concern | Tool |
| --- | --- |
| Rust format, lint | `cargo fmt` (stable), clippy with the lints in `[workspace.lints]` |
| Rust tests | cargo-nextest, `rstest` for cases and fixtures, `cargo test --doc` for doc examples |
| Python environment | uv, locked in `python/uv.lock` |
| Python extension build | maturin |
| Python format, lint | ruff |
| Python types | ty |
| Python tests | pytest |
| Hooks | pre-commit: file hygiene, typos, gitleaks, and the checks above |
| CI | GitHub Actions running `make pre-commit` and `make test` |

- The only Python environment is `python/.venv`, managed by uv.
- Rebuild the extension (`make build`) after changing Rust that Python calls; `make pytest`
  does this automatically.
- The Rust toolchain is pinned in `rust-toolchain.toml`. Third-party crate versions are declared
  once in `[workspace.dependencies]`; member crates use `{ workspace = true }`.
- Ask before adding a dependency that brings a framework with it (configuration systems,
  experiment trackers, async runtimes beyond what a crate already uses), and before adding or
  replacing a development tool.

## Data

- Layout is `$HOME/data/<vendor>/<venue>/<market type>/<instrument>/<dataset>/`, for example
  `$HOME/data/0xarchive/hyperliquid/perp/BTC-USD/`.
- Vendor data on disk is immutable. Never edit, re-sort, filter or "fix" it in place; anything
  derived is written elsewhere and must be reproducible from the vendor data plus code in this
  repo.
- Never write market data, caches, run outputs or model checkpoints into the git tree, except the
  arrays that `lob preprocess` builds under the git-ignored `data/preprocessed/`, the training
  runs under the git-ignored `runs/` and the compiled kernels under the git-ignored
  `.torchinductor_cache/`. Do not commit data samples larger than a few kilobytes; test fixtures
  are small and hand-checked.
- Do not run large data pulls unless explicitly asked. Vendor APIs are metered in credits and
  money. Small pulls for debugging (minutes of data, not days) are fine; state the expected cost
  before anything larger and wait for a go-ahead.
- Secrets live in `.env` (git-ignored; see `.env.example`). Never print, log, commit or paste an
  API key, including in command output and error messages.

### Data manifests

- Every command that downloads or imports vendor data also writes a manifest under
  `data_manifests/`, mirroring the data tree
  (`data_manifests/<vendor>/<venue>/<market type>/<instrument>/...`). The manifests are committed;
  the data is not.
- A manifest records, for each data file, its relative path, row count, covered time and block
  range, a SHA-256 of its rows and the vendor data it holds (dataset, symbol, window, API
  version): enough to verify a local copy and to pull it again. It records nothing that depends
  on how the file was encoded or fetched; `data_manifests/README.md` defines the row digest.
- Manifests are produced only by the tooling that writes the data. Never edit one by hand, and
  never write data without updating its manifest. Commit manifest changes together with the work
  that depends on the new data.

## Research correctness

- No lookahead. A feature at event `t` may use only information available at `t`; labels are the
  only place future data appears. Splits are chronological, never shuffled across time.
- Order events by the venue's sequence, not by timestamp alone: many events share a timestamp.
- Timestamps are UTC integers with the unit in the name (`ts_ms`, `ts_ns`). Never use local time
  or naive datetimes.
- Keep venue-native prices and sizes exact through ingestion; do not round or rescale them.
- Runs are reproducible: seeds, data window, code revision and configuration are recorded with
  every result. Report a metric only together with the split and window it was measured on.

## Writing conventions

Documentation, comments, READMEs and this file are terse, factual and impersonal.

- Describe only what exists in the codebase. Do not write about planned or future work.
- Do not write history or diary entries: what was changed, added, decided or tried.
- Leave out the obvious and the unnecessary. If a sentence tells the reader nothing the code,
  names or layout do not already say, delete it.
- Do not narrate what the code does, restate a name, describe the change being made ("now
  uses", "fixed", "new"), address the reader, or refer to a task or conversation. Do not leave
  commented-out code or banner and separator comments.

### Documentation

- Every public item is documented: in Rust each `pub` function, type, trait, constant and module
  (enforced by `missing_docs`); in Python each public function, class and method (enforced by
  ruff). Documentation on private items is optional; add it only when the contract is not clear
  from the name and types.
- Document the contract, not the implementation: what the item does or returns, units, ordering
  and input assumptions, and how it fails. Do not restate the signature.
- Rust uses rustdoc in the indicative mood ("Returns the best bid."). The first line is a
  one-sentence summary. Use `# Errors` on fallible functions, starting with "Returns an error
  if", and `# Panics` only when the function can panic, starting with "Panics if".
- Python uses Google-style docstrings. The summary line of a function is in the imperative mood
  ("Return the best bid."); a class or property is summarized as a noun phrase for what it holds
  ("Best bid in ticks."). Types belong in the signature, not in the docstring. Most docstrings
  are the summary line alone, with a sentence or two added only for what the name, types and
  summary leave unsaid: units, tensor shapes, ordering, edge cases.
- Sections, in this order, only where they add to the summary:
  - `Args:` when a parameter needs more than its name and type; it then lists every parameter
    (ruff checks that none is missing).
  - `Returns:` or `Yields:` when the value needs more than the summary says.
  - `Raises:` on a public function or class that raises to a caller, with every exception,
    including those raised by the package's functions that it calls.
- A dataclass field, like a setting, gets a comment above it only when its name and type leave
  its meaning, unit or shape unclear. Do not list fields under `Attributes:`.
- Test functions need no documentation; their names state the behavior under test.

### Comments

- Use comments sparingly. The default is no comment: names, types and structure carry the
  meaning.
- Write a comment only for what the code cannot say: why a non-obvious choice was made, an
  invariant that must hold, a venue or vendor quirk (with a link to its documentation), a unit or
  ordering assumption, or a known limitation.
- Form: sentence case, one blank line above a comment block. A single-line comment has no
  trailing period unless it ends with a URL. A multi-line comment is written as full sentences
  and ends with a period. Use American English.
- A `TODO:` states what is missing and why it is acceptable for now.

## Named values

- Write a literal where the name beside it says what it is: a struct field, a function
  argument, a well-known protocol value such as an HTTP status, a test input.
- Give a named constant to a number that stands in logic with nothing to name it, or that is
  needed in more than one place: a limit, a timeout, a tolerance, a buffer size.
- Put the unit in the name of a constant (`_MS`, `_BYTES`, `_TICKS`) or in its type. Place it
  at the top of its module, or next to its only user.

## Rust conventions

- Library crates return typed errors built with `thiserror`; binaries and orchestration code use
  `anyhow` with `.context("lowercase message")`. Bind errors as `e`.
- Panics are for broken internal invariants only. Untrusted input, I/O, network and configuration
  errors return `Result`. No `unwrap` or `expect` outside tests unless a comment states the
  invariant that makes it safe.
- `#![deny(unsafe_code)]` in every crate root unless the crate genuinely needs unsafe; then each
  unsafe block has a `SAFETY:` comment.
- Use the narrowest visibility. Any `#[allow(...)]` carries a `reason = "..."`.
- Library code never prints; it logs or returns values. Only binaries write to stdout and stderr.
- Unit tests live in an inline `mod tests`, are named `test_*` and use `#[rstest]`, with
  `#[case]` for parameterized inputs. Fixtures live in the crate's `test_data/`. Tests assert
  exact values and never need network access or an API key.
- Lines are at most 100 columns; `cargo fmt` decides the rest.

## Python conventions

- Python 3.12+. Every function signature is fully annotated; use `X | None`, built-in generics
  and `pathlib.Path`.
- Tests are plain pytest functions (no test classes), using fixtures and
  `pytest.mark.parametrize`.
- No `print` in library code. Lines are at most 100 columns; `ruff format` decides the rest.
- Modules have no import-time side effects: no network calls, file reads or environment loading
  at import.

## Working rules

- Read the affected code and look for an existing pattern before changing anything. Keep each
  change focused on the request; note unrelated problems instead of fixing them in passing.
- Do not weaken, delete or bypass a test or a lint to get a passing result. Fix the cause, or
  change the test only when the required behavior itself changed.
- Before calling work done, run `make check` and report what ran and what did not. If something
  cannot be verified, say so.

## Git

- The default branch is `main`. Push and open pull requests only when asked.
- Ask for a review before every commit. Pause at natural boundaries, such as a finished feature
  or component, summarize what changed and what was verified, and wait for review and permission
  to commit. Include the intended commit title and description in the request.
- The exception is an explicit instruction not to stop ("do not stop until done" or any variant).
  Then do not pause for review or questions under almost any condition; work through to the
  stated objective and report at the end.
- Every commit follows Conventional Commits: `<type>(<optional scope>): <description>`, with
  types `feat`, `fix`, `docs`, `refactor`, `perf`, `test`, `build`, `ci` and `chore`. The
  description is imperative, lowercase, at most 72 characters for the whole subject, with no
  trailing period. Use the body to explain why when it is not obvious.
- Never commit `.env`, data files, or build output.

## Disclosure and attribution

- Do not add an AI tool or model as an author, co-author, or contributor.
- Do not add `Co-authored-by:` trailers for AI tools or models.
- Do not add branded footers such as `Generated with ...` to commit messages or pull request text.
