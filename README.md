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
the command. `--dry-run` lists the partitions without spending credits. L4 diffs come from
WebSocket replays (`--replays`, at most 2 on the Free plan), the other datasets from the REST
API (`--workers`, at most 3), both at once.

## Preprocessing

`lob preprocess` builds arrays of events, features and targets from the stored L4 diffs,
checkpoints and trades, under `data/preprocessed/`.

```bash
lob preprocess all --symbol BTC --tick 1 --max-depth-ticks 20 \
    --feature-stride 10 --target-stride 1 \
    --start 2026-11-05 --end 2026-11-12
lob preprocess targets --symbol BTC --tick 1 --max-depth-ticks 20 \
    --feature-stride 10 --target-stride 1 \
    --start 2026-11-05 --end 2026-11-12
lob preprocess list
```

## Training

`lob_forecasting.train` trains one of three networks on the builds under `data/preprocessed/`:
`event_transformer` reads the events, `feature_perceptron` the features, and `flow_fusion`
both. Each run writes its settings, its scores per epoch, its best weights and a TensorBoard
event file to `runs/<UTC start time>/`. Compiled kernels are kept under
`.torchinductor_cache/` and reused by later runs.

```bash
uv run --project python python -m lob_forecasting.train --model flow_fusion
uv run --project python tensorboard --logdir runs
```

## License

[MIT](LICENSE)
