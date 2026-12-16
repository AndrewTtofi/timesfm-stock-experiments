# TimesFM Stock Market Experiments (Sentinel AI)

Containerized, zero-lookahead walk-forward research framework and Streamlit market intelligence dashboard for benchmarking Google **TimesFM** (`google/timesfm-2.5-200m-pytorch`, Apache-2.0) on daily stock market forecasting, structured for easy swapping to `google/timesfm-3.0-pytorch` for future multivariate & covariate experiments.

All Python packages, PyTorch (CUDA 12.8 by default, or CPU-only), and model weights run strictly inside Docker.

> **Disclaimer (Not Financial Advice):** This project is strictly for **educational, research, and paper-trading experimentation**. Nothing produced by this software, its forecasts, backtests, planners, or autopilot modules constitutes financial, investment, tax, or legal advice. Trading securities, options, or futures involves substantial risk of loss. If you choose to connect any live brokerage account, you do so entirely at your own risk.

> **Security Notice (Local-Only Dashboard):** The Streamlit UI has **no built-in authentication** and can manage broker API keys and trading controls. By default, `docker-compose.yml` binds the UI strictly to `127.0.0.1:8501`. **Never** expose port `8501` directly to the public internet without placing it behind an authenticated reverse proxy (TLS + auth), and never commit `data/` or `.env` files.

## Quick Start

### 1. Build the Docker Image (CUDA 12.8 GPU)
```bash
docker compose build
```

For CPU-only hosts (or machines without an NVIDIA GPU):
1. Override the PyTorch wheel index when building:
   ```bash
   PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu docker compose build
   ```
2. Remove or comment out the `deploy.resources.reservations.devices` GPU block in `docker-compose.yml` (or use a compose override file) before running `docker compose up`.

### 2. Run the Smoke Test (TimesFM 2.5 + SPY)
```bash
docker compose run --rm timesfm python scripts/smoke_test.py
```

### 3. Run Unit & Anti-Leakage Tests
```bash
docker compose run --rm timesfm pytest -v
```

### 4. Launch the Real-Time Web Dashboard (Streamlit + Plotly)
```bash
docker compose up -d ui
```
Then open **http://localhost:8501** in your browser for:
- **Live Forecast Monitor**: auto-refreshing intraday/daily Yahoo Finance quotes + GPU/CPU-accelerated TimesFM 2.5 forecast fan & watchlist batch scanner.
- **Walk-Forward Backtest Lab**: interactive saved-run explorer (with live strategy/cost simulation) + live streaming walk-forward runner.
- **Paper Trade Desk, Planner & Autopilot**: paper-first portfolio simulation, optional Alpaca Paper/Live bridge (with 4-lock LIVE safety guard), and Discord/Telegram alert routing stored locally in gitignored `data/`.

Stop the UI anytime with:
```bash
docker compose stop ui
```

### 5. Run a Walk-Forward Experiment via CLI
```bash
docker compose run --rm timesfm python scripts/run_experiment.py --config configs/default.yaml
```

CLI overrides are supported:
```bash
docker compose run --rm timesfm python scripts/run_experiment.py \
  --tickers SPY QQQ AAPL \
  --target log_return \
  --window-mode rolling \
  --strategy-mode long_flat \
  --cost-bps 5
```

Outputs (metrics CSVs, predictions parquet, and matplotlib plots) are written to `outputs/<run_id>/`.

## Configuration & Secrets

Copy `.env.example` to `.env` if you want to pass optional tokens via environment variables, or configure paper broker keys and Discord webhooks directly in the dashboard (stored locally inside gitignored `data/`).

## Cleanup (Remove Cached Model Weights)

Hugging Face model weights are stored in the named Docker volume `timesfm_hf_cache`. Remove everything cleanly with:
```bash
docker compose down -v
```

## Contributing

Contributions are welcome! Whether you want to report a bug, add forecasting baselines, strengthen risk guards, or improve the dashboard, please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening an issue or pull request.

## License

Licensed under the [Apache License 2.0](LICENSE).
