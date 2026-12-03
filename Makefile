SHELL := /usr/bin/env bash
.DEFAULT_GOAL := help

# The Python project lives in python/ and always uses python/.venv
UV := cd python && VIRTUAL_ENV= uv
UV_RUN := $(UV) run --no-sync

# Keep PyO3 pointed at the project interpreter so cargo and maturin builds
# share one configuration instead of invalidating each other's artifacts.
export PYO3_PYTHON := $(CURDIR)/python/.venv/bin/python

# The bindings crate is built by maturin and tested through pytest
CARGO_WORKSPACE := --workspace --exclude lob-forecasting-pyo3

.PHONY: help
help:  #-- Show this help
	@grep -hE '^[a-zA-Z0-9_-]+:.*#-- ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*#-- "} {printf "  %-20s %s\n", $$1, $$2}'

#== Setup and build

.PHONY: sync
sync:  #-- Create python/.venv and install locked dependencies
	$(UV) sync --locked

.PHONY: build
build:  #-- Build the PyO3 extension (release) into python/lob_forecasting
	$(UV_RUN) maturin develop --release --locked

.PHONY: build-debug
build-debug:  #-- Build the PyO3 extension unoptimized
	$(UV_RUN) maturin develop --locked

.PHONY: build-cli
build-cli:  #-- Build the lob command-line tool (release) at target/release/lob
	cargo build --release --locked -p lob-forecasting-cli

.PHONY: install
install: sync build  #-- Full setup from a fresh clone

.PHONY: pre-commit-install
pre-commit-install:  #-- Install the git pre-commit hook
	$(UV_RUN) pre-commit install

#== Formatting and static checks

.PHONY: format
format:  #-- Format Rust and Python sources in place
	cargo fmt --all
	$(UV_RUN) ruff format .
	$(UV_RUN) ruff check --select I --fix .

.PHONY: format-check
format-check:  #-- Fail if any source is not formatted
	cargo fmt --all -- --check
	$(UV_RUN) ruff format --check .

.PHONY: clippy
clippy:  #-- Lint Rust (all crates, all targets, warnings are errors)
	cargo clippy --workspace --all-targets --locked -- -D warnings

.PHONY: ruff
ruff:  #-- Lint Python
	$(UV_RUN) ruff check .

.PHONY: ty
ty:  #-- Type-check Python
	$(UV_RUN) ty check

.PHONY: lint
lint: format-check clippy ruff ty  #-- Run every static check

.PHONY: pre-commit
pre-commit:  #-- Run all pre-commit hooks on all files
	$(UV_RUN) pre-commit run --all-files

#== Tests

.PHONY: cargo-test
cargo-test:  #-- Run Rust unit, integration and doc tests
	cargo nextest run --locked --no-tests=warn $(CARGO_WORKSPACE)
	cargo test --doc --locked $(CARGO_WORKSPACE)

.PHONY: pytest
pytest: build  #-- Run Python tests against a fresh extension build
	$(UV_RUN) pytest

.PHONY: test
test: cargo-test pytest  #-- Run all tests

.PHONY: check
check: lint test  #-- Everything that must pass before a change is done

#== Housekeeping

.PHONY: clean
clean:  #-- Remove build artifacts (keeps python/.venv)
	cargo clean
	find python/lob_forecasting -name '*.so' -delete
	find python -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf python/.pytest_cache python/.ruff_cache
