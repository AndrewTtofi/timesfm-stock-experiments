from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from app.analytics import asset_links, asset_name
from src.evaluation.prediction_ledger import LivePredictionLedger
from src.trading.derivatives_paper import DerivativesPaperJournal
from src.trading.experiments_log import ExperimentsLog
from src.trading.paper_broker import LocalPaperBroker

OUTPUTS_ROOT = Path("outputs")

_TYPE_COLORS: dict[str, str] = {
    "Stock/ETF Plan": "#10B981",
    "Options Plan": "#38BDF8",
    "Futures Plan": "#F59E0B",
    "Scenario Studio": "#A78BFA",
    "Market Q&A": "#EC4899",
}


def _relative_age(created_at_str: str) -> str:
    """Turn 'YYYY-MM-DD HH:MM UTC' into a human-friendly age label like '4 mins ago' or '2 days ago'."""
    try:
        dt = datetime.strptime(created_at_str.replace(" UTC", "").strip(), "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        delta_s = max(int((datetime.now(timezone.utc) - dt).total_seconds()), 0)
        if delta_s < 60:
            return "just now"
        if delta_s < 3600:
            mins = delta_s // 60
            return f"{mins} min{'s' if mins != 1 else ''} ago"
        if delta_s < 86400:
            hrs = delta_s // 3600
            return f"{hrs} hr{'s' if hrs != 1 else ''} ago"
        days = delta_s // 86400
        return f"{days} day{'s' if days != 1 else ''} ago"
    except Exception:
        return ""


def _ticker_links_html(tickers_csv: str) -> str:
    syms = [t.strip().upper() for t in (tickers_csv or "").split(",") if t.strip()]
    if not syms:
        return '<span style="color:#64748B;">None</span>'
    chips = []
    for sym in syms[:10]:
        links = asset_links(sym)
        nm = html.escape(asset_name(sym))
        chips.append(
            f'<span style="display:inline-block; background:#0F172A; border:1px solid #334155; '
            f'border-radius:999px; padding:2px 9px; margin:2px 4px 2px 0; font-size:0.78rem;">'
            f'<b>{html.escape(sym)}</b> <span style="color:#94A3B8;">({nm})</span> '
            f'<a href="{links["yahoo"]}" target="_blank" style="color:#38BDF8; text-decoration:none; margin-left:4px;">YF↗</a> '
            f'<a href="{links["tradingview"]}" target="_blank" style="color:#10B981; text-decoration:none; margin-left:3px;">TV↗</a>'
            f"</span>"
        )
    return "".join(chips)


def _render_experiment_details_body(exp_rec: dict[str, object], key_prefix: str) -> None:
    """Render full structured inputs, outputs, and breakdown for a selected experiment."""
    exp_type = str(exp_rec.get("exp_type", "Experiment"))
    accent = _TYPE_COLORS.get(exp_type, "#38BDF8")
    created_s = str(exp_rec.get("created_at", ""))
    age_s = _relative_age(created_s)
    age_badge = f" · {age_s}" if age_s else ""
    budget_val = exp_rec.get("budget")
    budget_txt = f"${float(budget_val):,.0f}" if budget_val is not None and pd.notna(budget_val) else "—"
    risk_txt = str(exp_rec.get("risk_profile") or "—")
    horizon_txt = str(exp_rec.get("horizon") or "—")
    key_m = str(exp_rec.get("key_metric") or "—")
    tickers_html = _ticker_links_html(str(exp_rec.get("tickers") or ""))

    st.markdown(
        f"""
        <div class="exec-card" style="border-left-color:{accent}; margin-bottom:12px;">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:6px;">
            <span style="background:{accent}; color:#0B0F17; padding:2px 10px; border-radius:999px; font-size:0.75rem; font-weight:800;">
              #{exp_rec['id']} · {html.escape(exp_type)}
            </span>
            <span style="color:#94A3B8; font-size:0.80rem;">
              Created: <b>{html.escape(created_s)}</b>{html.escape(age_badge)}
            </span>
          </div>
          <h4 style="margin-top:4px; margin-bottom:6px;">{html.escape(str(exp_rec.get('title', '')))}</h4>
          <p style="font-size:0.88rem; color:#E2E8F0; margin-bottom:10px;">{html.escape(str(exp_rec.get('headline', '')))}</p>
          <div style="display:grid; grid-template-columns: repeat(2, 1fr); gap:8px; background:#0B1220; border:1px solid #1E293B; border-radius:8px; padding:10px 12px; font-size:0.83rem; margin-bottom:10px;">
            <div><span style="color:#94A3B8;">Budget / Capital:</span> <b>{budget_txt}</b></div>
            <div><span style="color:#94A3B8;">Risk Appetite:</span> <b>{html.escape(risk_txt)}</b></div>
            <div><span style="color:#94A3B8;">Horizon / DTE:</span> <b>{html.escape(horizon_txt)}</b></div>
            <div><span style="color:#94A3B8;">Headline Result:</span> <b style="color:{accent};">{html.escape(key_m)}</b></div>
          </div>
          <div style="font-size:0.82rem; margin-bottom:4px; color:#94A3B8;">Assets / Contracts Involved:</div>
          <div>{tickers_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Inputs Used
    in_dict = exp_rec.get("inputs", {})
    if isinstance(in_dict, dict) and in_dict:
        with st.expander("Parameters & Inputs Used", expanded=True):
            in_rows = [
                {"Parameter": str(k).replace("_", " ").title(), "Value": json.dumps(v) if isinstance(v, (dict, list)) else str(v)}
                for k, v in in_dict.items()
            ]
            st.dataframe(pd.DataFrame(in_rows), use_container_width=True, hide_index=True)

    # Structured Output Breakdown
    details = exp_rec.get("details")
    st.markdown("**Complete Saved Breakdown**")
    if isinstance(details, list) and details:
        for idx, item in enumerate(details):
            if isinstance(item, dict):
                p_title = str(item.get("plan", f"Plan {idx + 1}"))
                is_best = bool(item.get("best_match"))
                star = " ★ BEST MATCH" if is_best else ""
                with st.expander(f"{p_title}{star}", expanded=is_best or idx == 0):
                    summary_pairs = {
                        k: v for k, v in item.items() if not isinstance(v, (list, dict)) and k not in ("plan", "best_match")
                    }
                    if summary_pairs:
                        st.caption(
                            " · ".join(f"**{k.replace('_', ' ').title()}:** {v}" for k, v in summary_pairs.items())
                        )
                    for sub_k in ("holdings", "trades", "positions"):
                        if sub_k in item and isinstance(item[sub_k], list) and item[sub_k]:
                            st.dataframe(pd.DataFrame(item[sub_k]), use_container_width=True, hide_index=True)
    elif isinstance(details, dict) and details:
        if "bullets" in details and isinstance(details["bullets"], list):
            st.markdown(f"**Direct Answer:** {details.get('answer', '')}")
            for b in details["bullets"]:
                st.markdown(f"- {b}")
        else:
            flat_rows = [
                {"Metric": str(k).replace("_", " ").title(), "Value": str(v)}
                for k, v in details.items()
            ]
            st.dataframe(pd.DataFrame(flat_rows), use_container_width=True, hide_index=True)

    # Download full JSON snapshot
    snap_json = json.dumps(
        {
            "id": exp_rec.get("id"),
            "created_at": created_s,
            "exp_type": exp_type,
            "title": exp_rec.get("title"),
            "budget": budget_val,
            "risk_profile": risk_txt,
            "horizon": horizon_txt,
            "tickers": exp_rec.get("tickers"),
            "headline": exp_rec.get("headline"),
            "inputs": in_dict,
            "details": details,
            "notes": exp_rec.get("notes", ""),
        },
        indent=2,
        default=str,
    )
    st.download_button(
        "Download Full Experiment Snapshot (.json)",
        data=snap_json.encode("utf-8"),
        file_name=f"experiment_{exp_rec['id']}.json",
        mime="application/json",
        use_container_width=True,
        key=f"{key_prefix}_dl_{exp_rec['id']}",
    )


@st.dialog("Experiment Full Report", width="large")
def _open_experiment_modal(exp_rec: dict[str, object]) -> None:
    """Full pop-up modal displaying complete metadata, all plans, notes, and JSON export."""
    _render_experiment_details_body(exp_rec, key_prefix="modal")
    exp_log = ExperimentsLog()
    exp_id = int(exp_rec["id"])
    note_val = st.text_area(
        "Your Personal Note / Journal Entry",
        value=str(exp_rec.get("notes", "")),
        placeholder="e.g. Adopted Plan B on paper; checking back in 30 days...",
        key=f"modal_note_{exp_id}",
    )
    mc1, mc2 = st.columns(2)
    if mc1.button("Save Note", type="primary", use_container_width=True, key=f"modal_save_{exp_id}"):
        exp_log.update_note(exp_id, note_val)
        st.success("Saved note!")
        st.rerun()
    if mc2.button("Delete Experiment", use_container_width=True, key=f"modal_del_{exp_id}"):
        exp_log.delete_experiment(exp_id)
        st.warning(f"Deleted experiment #{exp_id}.")
        st.rerun()


def render_experiments_tab(
    section_title_fn: Callable[[str, str], None],
    info_icon_fn: Callable[[str, bool], str],
    column_help_fn: Callable[[list[str]], dict[str, st.column_config.Column]],
) -> None:
    st.subheader(
        "My Experiments & History Log (Click Any Row for Full Side Drawer or Modal)",
        help="Every Stock/ETF plan, Options plan, Futures plan, Scenario Studio simulation, and Direct Market Question you run is automatically saved to SQLite here. Click any row on the left to open its full inspector panel on the right — or pop it out into a large modal.",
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

    # --- Section 1: Filter Bar + Master-Detail Split (Table Left | Inspector Drawer Right) ---
    section_title_fn(
        "1. Interactive Experiments Log — Click Any Row to Inspect on the Right",
        "Click the checkbox/row on the left table to immediately load all details (creation time, age, inputs, exact holdings/strikes, clickable research links, and notes) in the right-side inspector drawer, or click 'Pop Out Full Modal' for a full-screen view.",
    )

    f1, f2, f3 = st.columns([1.3, 2.5, 1.0])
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
        filtered_df = filtered_df.reset_index(drop=True)
        display_df = filtered_df.copy()
        display_df["Age"] = display_df["created_at"].apply(_relative_age)

        # Master (Left) | Detail Drawer (Right)
        left_col, right_col = st.columns([1.28, 1.12], gap="large")

        with left_col:
            st.caption("Click any row below to open its full details in the right-side panel:")
            display_cols = [
                "id",
                "created_at",
                "Age",
                "exp_type",
                "title",
                "budget",
                "key_metric",
                "notes",
            ]
            selection_event = st.dataframe(
                display_df[display_cols],
                use_container_width=True,
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="exp_master_table",
                height=520,
                column_config={
                    "id": st.column_config.NumberColumn("ID", format="%d"),
                    "created_at": st.column_config.Column("Created (UTC)"),
                    "Age": st.column_config.Column("When"),
                    "exp_type": st.column_config.Column("Type"),
                    "title": st.column_config.Column("Experiment"),
                    "budget": st.column_config.NumberColumn("Budget ($)", format="$%.0f"),
                    "key_metric": st.column_config.Column("Key Outcome"),
                    "notes": st.column_config.Column("Note"),
                },
            )

            selected_rows = []
            try:
                selected_rows = list(selection_event.selection.rows)
            except Exception:
                selected_rows = []

            if selected_rows:
                sel_idx = int(selected_rows[0])
                selected_id = int(filtered_df.iloc[sel_idx]["id"])
                st.session_state["exp_selected_id"] = selected_id
            else:
                # Default to last selected (if still in filtered list) or most recent row
                prev_id = st.session_state.get("exp_selected_id")
                valid_ids = [int(x) for x in filtered_df["id"].tolist()]
                selected_id = prev_id if prev_id in valid_ids else valid_ids[0]

        with right_col:
            exp_rec = exp_log.get_experiment(selected_id)
            if exp_rec:
                top_r1, top_r2 = st.columns([2.2, 1.3])
                top_r1.markdown("#### Selected Experiment Inspector")
                if top_r2.button(
                    "Pop Out Full Modal ↗",
                    use_container_width=True,
                    key=f"exp_popout_{selected_id}",
                    help="Opens this experiment in a large full-detail modal overlay.",
                ):
                    _open_experiment_modal(exp_rec)

                _render_experiment_details_body(exp_rec, key_prefix="drawer")

                note_val = st.text_area(
                    "Personal Note / Takeaway",
                    value=str(exp_rec.get("notes", "")),
                    placeholder="e.g. Adopted Plan B on paper; checking back in 30 days...",
                    key=f"drawer_note_{selected_id}",
                    height=80,
                )
                nb1, nb2 = st.columns(2)
                if nb1.button("Save Note", type="primary", use_container_width=True, key=f"drawer_save_{selected_id}"):
                    exp_log.update_note(selected_id, note_val)
                    st.success("Note saved!")
                    st.rerun()
                if nb2.button("Delete Experiment", use_container_width=True, key=f"drawer_del_{selected_id}"):
                    exp_log.delete_experiment(selected_id)
                    st.session_state.pop("exp_selected_id", None)
                    st.warning(f"Deleted experiment #{selected_id}.")
                    st.rerun()

        # --- Section 2: Side-by-Side Comparison ---
        if len(filtered_df) >= 2:
            st.divider()
            section_title_fn(
                "2. Side-by-Side Experiment Comparison",
                "Select 2 or more logged experiments to compare creation dates, budgets, horizons, tickers, and outcomes side by side.",
            )
            id_options = [
                f"#{int(r['id'])} · {r['created_at']} · {r['exp_type']} — {r['title']}"
                for _, r in filtered_df.iterrows()
            ]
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

    # --- Section 3: Unified View of Paper Portfolios & Historical GPU Backtests ---
    st.divider()
    section_title_fn(
        "3. Active Paper Tests & Saved Historical GPU Backtests",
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
                st.session_state.pop("exp_selected_id", None)
                st.warning("Cleared all interactive experiment history (your Paper Portfolios & Backtests were untouched).")
                st.rerun()
