# Contributing to Sentinel AI (`timesfm-stock-experiments`)

Thank you for your interest in contributing! We welcome bug reports, research ideas, backtest improvements, UI/UX enhancements, documentation updates, and pull requests.

> **Reminder:** This repository is for **educational, research, and paper-trading experimentation only** — never financial advice.

---

## Ways to Contribute

- **Report bugs or edge cases:** Open a GitHub Issue with reproduction steps, expected vs. actual behavior, and relevant logs (scrubbed of any API keys, webhooks, or account info).
- **Propose features or research ideas:** Open an Issue to discuss new forecasting models, evaluation metrics, risk shields, or UI improvements before large refactors.
- **Submit Pull Requests:** Bug fixes, unit tests, documentation improvements, and well-scoped feature PRs are always welcome.

---

## Development Setup

All Python dependencies, PyTorch, and TimesFM model weights run inside Docker so host environments stay clean.

1. **Fork and clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/timesfm-stock-experiments.git
   cd timesfm-stock-experiments
   git checkout -b feat/your-feature-name
   ```

2. **Build the Docker image:**
   - **NVIDIA GPU (CUDA 12.8):**
     ```bash
     docker compose build
     ```
   - **CPU-only hosts:**
     ```bash
     PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu docker compose build
     ```
     *(Remove or override the `deploy.resources.reservations.devices` GPU block in `docker-compose.yml` when running without an NVIDIA GPU.)*

3. **Run the full test suite:**
   ```bash
   docker compose run --rm timesfm pytest -v
   ```
   *(Or inside a running UI container: `docker exec -e PYTHONPATH=/workspace timesfm-stock-ui pytest -q`.)*

---

## Core Engineering & Safety Guidelines

1. **Zero Look-Ahead Bias (Strict Anti-Leakage):**
   - Walk-forward evaluation, features, regime filters, and signals must **only** use information available at or before decision time $t$.
   - Any changes to data loading, target generation, or backtesting must pass `tests/test_no_leakage.py` and include unit tests covering new logic.

2. **Paper-First & Live-Trading Safety Guards:**
   - Default to `DEMO` / paper trading everywhere.
   - Never weaken or bypass the 4-lock LIVE trading safety guards, kill-switch protections, daily loss/drawdown circuit-breakers, or DEMO/LIVE key separation in `src/trading/broker_bridge.py` and `src/trading/autopilot_engine.py`.

3. **Never Commit Secrets or Local Data:**
   - Never commit `.env`, `data/` (`broker_keys.json`, `alert_settings.json`, SQLite DBs), `outputs/`, API keys, Discord webhooks, or personal filesystem paths.

4. **Plain-English UX:**
   - Dashboard text, tooltips, and alerts aim to be clear and accessible ("plain English") — explain dollar impact, risk, and actions clearly rather than relying solely on raw jargon.
   - Avoid 4-space indented lines inside `st.markdown(..., unsafe_allow_html=True)` (CommonMark renders them as code blocks), and use valid `sprintf-js` formats in Streamlit `NumberColumn` (`$%.2f`, `%.1f%%`).

5. **Keep PRs Focused & Tested:**
   - Add or update `pytest` tests under `tests/` for any bug fix or behavioral change.
   - Keep commits clean and describe *why* the change was made in your PR description.

---

## Pull Request Checklist

- [ ] All tests pass (`pytest -v`)
- [ ] New behavior or bug fixes include unit tests
- [ ] No secrets, credentials, `data/` artifacts, or personal paths included
- [ ] Documentation / `README.md` updated if configuration or CLI flags changed

---

## License

By contributing to this repository, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
