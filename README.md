# TimesFM Stock Market Experiments

Containerized, zero-lookahead walk-forward research framework for benchmarking Google **TimesFM** (`google/timesfm-2.5-200m-pytorch`, Apache-2.0) on daily stock market forecasting, structured for easy swapping to `google/timesfm-3.0-pytorch` for future multivariate & covariate experiments.

All Python packages, PyTorch (CUDA 12.8 for RTX 5080 / `sm_120`), and model weights run strictly inside Docker.

## Quick Start

### 1. Build the Docker Image (CUDA 12.8 GPU)
```bash
docker compose build
```

For CPU-only hosts, override the PyTorch wheel index:
```bash
PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu docker compose build
```

### 2. Run the Smoke Test (GPU + TimesFM 2.5 + SPY)
```bash
docker compose run --rm timesfm python scripts/smoke_test.py
```

### 3. Run Anti-Leakage Unit Tests
```bash
docker compose run --rm timesfm pytest -v
```

### 4. Launch the Real-Time Web Dashboard (Streamlit + Plotly)
```bash
docker compose up -d ui
```
Then open **http://localhost:8501** in your browser for:
- **Live Forecast Monitor**: auto-refreshing intraday/daily Yahoo Finance quotes + GPU-accelerated TimesFM 2.5 forecast fan & watchlist batch scanner.
- **Walk-Forward Backtest Lab**: interactive saved-run explorer (with live strategy/cost simulation) + live streaming walk-forward runner.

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

## Cleanup (Remove Cached Model Weights)

Hugging Face model weights are stored in the named Docker volume `timesfm_hf_cache`. Remove everything cleanly with:
```bash
docker compose down -v
```
