from __future__ import annotations

import html
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from src.evaluation.prediction_ledger import LivePredictionLedger
from src.trading.derivatives_paper import DerivativesPaperJournal
from src.trading.experiments_log import ExperimentsLog
from src.trading.paper_broker import LocalPaperBroker

OUTPUTS_ROOT = Path("outputs")


def render_experiments_tab(
    section_title_fn: Callable[[str, str], None],
    info_icon_fn: Callable[[str, bool], str],
    column_help_fn: Callable[[list[str]], dict[str, st.column_config.Column]],
) -> None:
    st.subheader(
        "My Experiments & History Log (Auto-Saved Across Refreshes)",
        help="Every Stock/ETF plan, Options plan, Futures plan, Scenario Studio simulation, and Direct Market Question you run is automatically recorded in SQLite here — plus a unified view of your active Paper Portfolios, Prediction Ledger, and saved GPU backtests.",
    )

    exp_log = ExperimentsLog()
    all_df = exp_log.list_experiments()
    deriv_journal = DerivativesPaperJournal()
    deriv_open = deriv_journal.list_positions(status="OPEN")
    broker = LocalPaperBroker()
    stock_pos = broker.get_positions_raw()
    ledger = LivePredictionLedger()
    ledger_df = ledger.get_all(limit=10_000)
    backtest_dirs = (
        sorted(
            [p for p in OUTPUTS_ROOT.iterdir() if p.is_dir() and (p / "predictions.parquet").exists()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if OUTPUTS_ROOT.exists()
        else []
    )

    # Top KPI summary bar
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Total Experiments Logged",
        f"{len(all_df)}",
        help="Total interactive plans, scenarios, and market queries automatically saved to SQLite.",
    )
    planner_cnt = (
        int(all_df["exp_type"].isin(["Stock/ETF Plan", "Options Plan", "Futures Plan"]).sum())
        if not all_df.empty
        else 0
    )
    k2.metric(
        "Planner Runs",
        f"{planner_cnt}",
        help="Count of 3-plan Investment Planner runs across Stocks/ETFs, Options, and Futures.",
    )
    k3.metric(
        "Active Paper Positions",
        f"{len(stock_pos) + len(deriv_open)}",
        help="Open positions across your Stock/ETF Paper Portfolio and Options/Futures Paper Book.",
    )
    k4.metric(
        "Tracked Predictions",
        f"{len(ledger_df)}",
        help="Timestamped TimesFM predictions logged in your Live Prediction Ledger.",
    )
    k5.metric(
        "Saved GPU Backtests",
        f"{len(backtest_dirs)}",
        help="Walk-forward historical validation runs saved in outputs/.",
    )

    st.divider()

    # --- Section 1: Filterable Interactive Experiment History ---
    section_title_fn(
        "1. Interactive Experiments Log (Plans, Scenarios & Market Q&A)",
        "Filter by category or search by ticker, strategy, or personal note. Nothing here is lost on browser refresh.",
    )

    f1, f2, f3 = st.columns([1.4, 2.4, 1.0])
    type_filter = f1.selectbox(
        "Filter by Experiment Type",
        ["All", "Stock/ETF Plan", "Options Plan", "Futures Plan", "Scenario Studio", "Market Q&A"],
        index=0,
        key="exp_type_filter",
    )
    search_q = f2.text_input(
        "Search Experiments (ticker, title, or note)",
        value="",
        placeholder="e.g. NVDA, $1,000, Balanced, Gold, Iron Condor...",
        key="exp_search_q",
    )
    f3.write("")
    f3.write("")
    if not all_df.empty:
        csv_bytes = all_df.drop(columns=["inputs_json", "details_json"], errors="ignore").to_csv(index=False).encode("utf-8")
        f3.download_button(
            "Export CSV",
            data=csv_bytes,
            file_name="timesfm_my_experiments.csv",
            mime="text/csv",
            use_container_width=True,
            help="Download your full experiment history as a CSV spreadsheet.",
        )

    filtered_df = exp_log.list_experiments(exp_type=type_filter, search=search_q)

    if filtered_df.empty:
        st.info(
            "No experiments match your filter yet! Go to **Investment Planner**, **Scenario Studio**, or **Ask & Query** and run any plan or simulation — it will appear here automatically."
        )
    else:
        display_cols = [
            "id",
            "created_at",
            "exp_type",
            "title",
            "budget",
            "risk_profile",
            "horizon",
            "tickers",
            "key_metric",
            "notes",
        ]
        st.dataframe(
            filtered_df[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "id": st.column_config.NumberColumn("ID", format="%d"),
                "created_at": st.column_config.Column("Saved At"),
                "exp_type": st.column_config.Column("Type"),
                "title": st.column_config.Column("Experiment"),
                "budget": st.column_config.NumberColumn("Budget ($)", format="$%.0f"),
                "risk_profile": st.column_config.Column("Risk"),
                "horizon": st.column_config.Column("Horizon"),
                "tickers": st.column_config.Column("Tickers"),
                "key_metric": st.column_config.Column("Key Outcome"),
                "notes": st.column_config.Column("Your Notes"),
            },
        )

        # --- Section 2: Inspect, Annotate, Compare or Delete ---
        st.divider()
        section_title_fn(
            "2. Inspect Experiment Details, Add Notes & Compare",
            "Pick any logged experiment to view its exact inputs, full holdings/strikes/contracts breakdown, save a personal note, or compare multiple experiments side by side.",
        )

        id_options = [
            f"#{int(r['id'])} · {r['created_at']} · {r['exp_type']} — {r['title']}"
            for _, r in filtered_df.iterrows()
        ]
        selected_label = st.selectbox("Select Experiment to Inspect", id_options, key="exp_inspect_sel")
        selected_id = int(selected_label.split("·")[0].replace("#", "").strip())
        exp_rec = exp_log.get_experiment(selected_id)

        if exp_rec:
            st.markdown(
                f"""
                <div class="exec-card">
                  <h4>#{exp_rec['id']} · {html.escape(str(exp_rec['title']))}
                      <span style="color:#94A3B8; font-weight:400; font-size:0.86rem; margin-left:8px;">({html.escape(str(exp_rec['exp_type']))} · {html.escape(str(exp_rec['created_at']))})</span></h4>
                  <p>{html.escape(str(exp_rec['headline']))}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            d_left, d_right = st.columns([1.0, 1.8])
            with d_left:
                st.markdown("**Inputs Used**")
                in_dict = exp_rec.get("inputs", {})
                if isinstance(in_dict, dict) and in_dict:
                    in_df = pd.DataFrame([{"Parameter": str(k), "Value": str(v)} for k, v in in_dict.items()])
                    st.dataframe(in_df, use_container_width=True, hide_index=True)

                note_val = st.text_area(
                    "Personal Note / Takeaway",
                    value=str(exp_rec.get("notes", "")),
                    placeholder="e.g. Adopted Plan B on paper; checking back in 30 days...",
                    key=f"exp_note_{selected_id}",
                )
                nb1, nb2 = st.columns(2)
                if nb1.button("Save Note", type="primary", use_container_width=True, key=f"exp_save_note_{selected_id}"):
                    exp_log.update_note(selected_id, note_val)
                    st.success("Note saved!")
                    st.rerun()
                if nb2.button("Delete Experiment", use_container_width=True, key=f"exp_del_{selected_id}"):
                    exp_log.delete_experiment(selected_id)
                    st.warning(f"Deleted experiment #{selected_id}.")
                    st.rerun()

            with d_right:
                st.markdown("**Saved Output Breakdown**")
                details = exp_rec.get("details")
                if isinstance(details, list) and details:
                    for item in details:
                        if isinstance(item, dict):
                            p_title = item.get("plan", "Result")
                            star = " ★ BEST MATCH" if item.get("best_match") else ""
                            with st.expander(f"{p_title}{star}", expanded=bool(item.get("best_match"))):
                                summary_pairs = {
                                    k: v for k, v in item.items() if not isinstance(v, (list, dict)) and k not in ("plan", "best_match")
                                }
                                if summary_pairs:
                                    st.caption(" · ".join(f"**{k}:** {v}" for k, v in summary_pairs.items()))
                                for sub_k in ("holdings", "trades", "positions"):
                                    if sub_k in item and isinstance(item[sub_k], list) and item[sub_k]:
                                        st.dataframe(pd.DataFrame(item[sub_k]), use_container_width=True, hide_index=True)
                elif isinstance(details, dict) and details:
                    flat_rows = [{"Field": str(k), "Value": str(v)} for k, v in details.items()]
                    st.dataframe(pd.DataFrame(flat_rows), use_container_width=True, hide_index=True)

        if len(filtered_df) >= 2:
            st.divider()
            section_title_fn(
                "3. Side-by-Side Experiment Comparison",
                "Select 2 or more logged experiments to compare budgets, horizons, tickers, and outcomes side by side.",
            )
            cmp_picks = st.multiselect(
                "Choose Experiments to Compare",
                id_options,
                default=id_options[: min(3, len(id_options))],
                key="exp_cmp_picks",
            )
            if cmp_picks:
                cmp_ids = [int(lbl.split("·")[0].replace("#", "").strip()) for lbl in cmp_picks]
                cmp_df = filtered_df[filtered_df["id"].isin(cmp_ids)][
                    ["id", "created_at", "exp_type", "title", "budget", "risk_profile", "horizon", "tickers", "headline", "notes"]
                ]
                st.dataframe(
                    cmp_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={"budget": st.column_config.NumberColumn("Budget ($)", format="$%.0f")},
                )

    # --- Section 4: Unified View of Paper Portfolios & Historical GPU Backtests ---
    st.divider()
    section_title_fn(
        "4. Active Paper Tests & Saved Historical GPU Backtests",
        "All of your live paper positions and saved walk-forward research benchmarks in one place.",
    )
    p_col, b_col = st.columns(2)
    with p_col:
        st.markdown("**Active Paper Positions (SQLite — Permanent)**")
        paper_rows: list[dict[str, object]] = []
        for sym, pos in stock_pos.items():
            paper_rows.append(
                {
                    "Book": "Stock/ETF Paper",
                    "Ticker": sym,
                    "Strategy / Side": "LONG Shares",
                    "Qty": round(float(pos["shares"]), 4),
                    "Entry ($)": round(float(pos["avg_cost"]), 2),
                    "Stop ($)": round(float(pos["stop_loss"]), 2) if pos["stop_loss"] else None,
                }
            )
        if not deriv_open.empty:
            for _, r in deriv_open.iterrows():
                paper_rows.append(
                    {
                        "Book": f"{r['asset_type']} Paper",
                        "Ticker": r["ticker"],
                        "Strategy / Side": f"{r['direction']} · {r['strategy']}",
                        "Qty": round(float(r["contracts"]), 2),
                        "Entry ($)": round(float(r["entry_spot"]), 2),
                        "Stop ($)": round(float(r["stop_level"]), 2) if pd.notna(r["stop_level"]) else None,
                    }
                )
        if paper_rows:
            st.dataframe(
                pd.DataFrame(paper_rows),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Entry ($)": st.column_config.NumberColumn("Entry ($)", format="$%.2f"),
                    "Stop ($)": st.column_config.NumberColumn("Stop ($)", format="$%.2f"),
                },
            )
        else:
            st.caption("No active paper positions yet — click **Adopt** inside Investment Planner or Trade Desk to start tracking.")

    with b_col:
        st.markdown("**Saved Walk-Forward Backtest Runs (`outputs/`)**")
        if backtest_dirs:
            bt_rows = []
            for d in backtest_dirs[:10]:
                ov_p = d / "summary_overall.csv"
                tickers_str = ""
                if ov_p.exists():
                    try:
                        ov = pd.read_csv(ov_p)
                        tickers_str = ", ".join(sorted(ov["ticker"].dropna().unique().tolist()))
                    except Exception:
                        pass
                bt_rows.append({"Run Folder": d.name, "Tickers": tickers_str})
            st.dataframe(pd.DataFrame(bt_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No saved walk-forward backtests yet — run one in **Model Track Record**.")

    if not all_df.empty:
        with st.expander("Danger Zone · Clear Interactive Experiment History"):
            if st.button("Delete All Logged Interactive Experiments", key="exp_clear_all"):
                exp_log.clear_all()
                st.warning("Cleared all interactive experiment history (your Paper Portfolios & Backtests were untouched).")
                st.rerun()
