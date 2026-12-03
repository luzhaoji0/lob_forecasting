# lob_forecasting

Model training and research for limit order book forecasting.

## Setup

Requires [rustup](https://rustup.rs), [uv](https://docs.astral.sh/uv/),
[cargo-nextest](https://nexte.st) and `make`.

```bash
cp .env.example .env
make install
make check
```

`make help` lists every command.

## Vendor data

`make build-cli` builds `target/release/lob`. It reads `OXARCHIVE_API_KEY` from `.env`, writes
data under `$HOME/data` and manifests under `data_manifests/`.

```bash
lob oxarchive usage
lob oxarchive pull --symbol BTC --start 2026-11-10T21:00:00Z --end 2026-11-10T23:00:00Z \
    --max-credits 2500
lob oxarchive verify --symbol BTC --start 2026-11-10T21:00:00Z --end 2026-11-10T23:00:00Z
```

`pull` skips partitions that are already stored, so an interrupted run is resumed by repeating
the command. `--dry-run` lists the partitions without spending credits.

## License

[MIT](LICENSE)
