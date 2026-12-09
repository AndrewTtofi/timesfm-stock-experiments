from __future__ import annotations

import os
import time

import numpy as np
import torch

from src.config import ModelConfig
from src.data.loader import fetch_ohlcv
from src.data.targets import build_target_series
from src.models.timesfm_2p5 import TimesFM2p5Forecaster


def main() -> None:
    print("=== 1. PyTorch & CUDA Environment Check ===")
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    print(f"CUDA version    : {torch.version.cuda}")
    print(f"HF_HOME         : {os.environ.get('HF_HOME')}")

    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"GPU device      : {device_name} (compute capability {cap[0]}.{cap[1]})")
        print(f"Compiled archs  : {torch.cuda.get_arch_list()}")
        # Quick GPU matmul test to confirm native kernel support (e.g. sm_120 on RTX 5080)
        a = torch.randn(256, 256, device="cuda")
        b = a @ a.T
        torch.cuda.synchronize()
        print(f"CUDA matmul OK  : mean={b.mean().item():.4f}")
    else:
        print("Running in CPU mode.")

    print("\n=== 2. Market Data Fetch Check (SPY) ===")
    ohlcv = fetch_ohlcv(
        ticker="SPY",
        start_date="2023-01-01",
        end_date=None,
        cache_dir="data",
        use_cache=True,
        auto_adjust=True,
    )
    prepared = build_target_series(ohlcv, ticker="SPY", target_type="log_return")
    print(
        f"Loaded {len(prepared.target)} daily log returns for SPY "
        f"({prepared.target.index[0].date()} -> {prepared.target.index[-1].date()})"
    )

    print("\n=== 3. TimesFM 2.5 (google/timesfm-2.5-200m-pytorch) Forecast Check ===")
    t0 = time.perf_counter()
    cfg = ModelConfig(
        name="timesfm_2p5",
        repo_id="google/timesfm-2.5-200m-pytorch",
        max_context=256,
        max_horizon=16,
        infer_is_positive=False,
        torch_compile=False,
        batch_size=4,
    )
    forecaster = TimesFM2p5Forecaster(cfg, infer_is_positive=False)
    context = prepared.target.to_numpy(dtype=np.float32)[-256:]
    out = forecaster.predict_batch(contexts=[context], horizon=5)
    elapsed = time.perf_counter() - t0

    print(f"Load + forecast time : {elapsed:.2f}s")
    print(f"Point shape          : {out.point.shape}")
    print(f"Quantiles shape      : {out.quantiles.shape}")
    print(f"5-day point log-ret  : {np.round(out.point[0], 6).tolist()}")
    print(f"Day-1 q10/q50/q90    : {[round(float(out.quantiles[0, 0, i]), 6) for i in (0, 4, 8)]}")
    assert np.all(np.isfinite(out.point)), "Non-finite point predictions!"
    assert np.all(np.isfinite(out.quantiles)), "Non-finite quantile predictions!"
    assert np.all(np.diff(out.quantiles[0], axis=-1) >= -1e-6), "Quantile crossing detected!"
    print("\nSMOKE TEST PASSED.")


if __name__ == "__main__":
    main()
