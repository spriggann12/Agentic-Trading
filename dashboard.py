#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit Dashboard for Gemini-powered Multi-Agent Trader
- Live: shows paper equity, open trade(s), loss streak, LLM suggestions & AI logs
- Backtest: shows bt_equity + trades and summary metrics
- Auto-refresh using streamlit-autorefresh
"""

import os
import json
from datetime import datetime
from typing import Dict, Any, List

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from streamlit_autorefresh import st_autorefresh

STATE_FILE = os.getenv("STATE_FILE", "trading_state.json")

# ---------- Helpers ----------
def load_state(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {
            "bt_equity": [], "bt_trades": [], "per_tf": {}
        }
    with open(path, "r") as f:
        return json.load(f)

def df_from_trades(trades: List[Dict[str, Any]]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(columns=[
            "symbol","tf","signal","entry","exit","pnl_usdt","opened_at","closed_at","status","reason","id"
        ])
    rows = []
    for t in trades:
        rows.append({
            "symbol": t.get("symbol",""),
            "tf": t.get("tf",""),
            "signal": t.get("signal",""),
            "entry": t.get("entry_price") or t.get("entry_px"),
            "exit": t.get("exit_price") or t.get("exit_px"),
            "pnl_usdt": t.get("pnl_usdt") if "pnl_usdt" in t else t.get("pnl"),
            "opened_at": t.get("opened_at") or t.get("entry_ts"),
            "closed_at": t.get("closed_at") or t.get("exit_ts"),
            "status": t.get("status","closed" if t.get("exit_price") or t.get("exit_px") else "open"),
            "reason": t.get("reason",""),
            "id": t.get("id","")
        })
    df = pd.DataFrame(rows)
    if not df.empty and "closed_at" in df.columns:
        df["closed_at_sort"] = pd.to_datetime(df["closed_at"], errors="coerce")
        df = df.sort_values(["closed_at_sort"], ascending=False).drop(columns=["closed_at_sort"])
    for col in ("entry","exit","pnl_usdt"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def equity_df_from_state(state: Dict[str, Any]) -> pd.DataFrame:
    eq_list = state.get("bt_equity") or []
    if not eq_list:
        return pd.DataFrame([{"ts": datetime.utcnow().isoformat(), "equity": state.get("equity", 0)}])
    df = pd.DataFrame(eq_list)
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    return df

def kpi(val: float) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "-"
    try:
        return f"{float(val):,.2f}"
    except Exception:
        return str(val)

# ---------- UI ----------
st.set_page_config(
    page_title="Gemini Multi-Agent Trader",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Gemini Multi-Agent Trader — Dashboard")

# Sidebar controls
st.sidebar.header("Controls")
state_file = st.sidebar.text_input("State file path", STATE_FILE)
refresh_sec = st.sidebar.slider("Auto-refresh (seconds)", 5, 120, 15, step=5)
enable_refresh = st.sidebar.checkbox("Enable auto-refresh", True)
show_backtest = st.sidebar.checkbox("Show backtest panels (bt_equity/bt_trades) if present", True)
show_live = st.sidebar.checkbox("Show live panels (open trade, last market/risk)", True)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Run the bot in another terminal:\n\n"
    "`python bot_gemini.py --once`\n\n"
    "`python bot_gemini.py --interval 60`\n\n"
    "`python bot_gemini.py --backtest ...`"
)

# Auto-refresh
if enable_refresh:
    st_autorefresh(interval=refresh_sec * 1000, key="auto_refresh")

st.caption(f"Reading: `{state_file}`")
state = load_state(state_file)

# Backtest panels
if show_backtest:
    st.header("🧪 Backtest")
    eq_df = equity_df_from_state(state)
    if not eq_df.empty:
        st.subheader("Equity Curve")
        fig = px.line(eq_df, x="ts", y="equity", title="Equity Over Time")
        st.plotly_chart(fig, use_container_width=True, theme="streamlit")
        # Add analytics for backtest
        if 'equity' in eq_df.columns:
            rets = eq_df['equity'].pct_change().fillna(0)
            sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0
            eq_df['cummax'] = eq_df['equity'].cummax()
            dd = ((eq_df['equity'] - eq_df['cummax']) / eq_df['cummax']) * 100
            max_dd = dd.min()
            col1, col2 = st.columns(2)
            col1.metric("Sharpe Ratio", f"{sharpe:.2f}")
            col2.metric("Max Drawdown (%)", f"{max_dd:.2f}")
    else:
        st.info("No backtest equity (`bt_equity`) available.")
    st.subheader("Backtest Trades (`bt_trades`)")
    df_bt = df_from_trades(state.get("bt_trades", []))
    st.dataframe(df_bt, use_container_width=True, height=360)
    if not df_bt.empty and "pnl_usdt" in df_bt.columns:
        pnls = pd.to_numeric(df_bt["pnl_usdt"], errors="coerce").fillna(0.0)
        wins = (pnls > 0).sum(); total = len(pnls)
        win_rate = (wins/total)*100 if total else 0
        total_pnl = pnls.sum()
        avg_win = pnls[pnls > 0].mean() if wins > 0 else 0
        avg_loss = pnls[pnls <= 0].mean() if (total - wins) > 0 else 0
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Trades", total)
        col2.metric("Win Rate (%)", f"{win_rate:.1f}")
        col3.metric("Total PnL (USDT)", f"{total_pnl:.2f}")
        col4.metric("Avg Win/Loss", f"{avg_win:.2f} / {avg_loss:.2f}")
        # Pie chart for win/loss
        fig_pie = px.pie(names=['Wins', 'Losses'], values=[wins, total - wins], title="Win/Loss Distribution")
        st.plotly_chart(fig_pie, use_container_width=True)
        # Cumulative PnL plot
        df_bt['closed_at'] = pd.to_datetime(df_bt['closed_at'], errors='coerce')
        df_bt = df_bt.sort_values('closed_at')
        df_bt['cum_pnl'] = df_bt['pnl_usdt'].cumsum()
        fig_cum = px.line(df_bt, x='closed_at', y='cum_pnl', title="Cumulative PnL")
        st.plotly_chart(fig_cum, use_container_width=True)

# Per Timeframe Bots
if show_live:
    st.header("📡 Live (Paper) - Per Timeframe Bots")
    for tf in sorted(state.get("per_tf", {}).keys()):
        sub = state["per_tf"][tf]
        with st.expander(f"Timeframe: {tf}"):
            # Compute analytics
            hist_df = pd.DataFrame(sub.get("history", []))
            win_rate = 0
            total_pnl = 0
            avg_win = 0
            avg_loss = 0
            total_trades = 0
            wins = 0
            cum_pnl_df = pd.DataFrame()
            if not hist_df.empty and "pnl_usdt" in hist_df.columns:
                hist_df['pnl_usdt'] = pd.to_numeric(hist_df['pnl_usdt'], errors='coerce').fillna(0)
                total_pnl = hist_df['pnl_usdt'].sum()
                total_trades = len(hist_df)
                wins = (hist_df['pnl_usdt'] > 0).sum()
                win_rate = (wins / total_trades * 100) if total_trades else 0
                avg_win = hist_df[hist_df['pnl_usdt'] > 0]['pnl_usdt'].mean() if wins > 0 else 0
                avg_loss = hist_df[hist_df['pnl_usdt'] <= 0]['pnl_usdt'].mean() if (total_trades - wins) > 0 else 0
                hist_df['closed_at'] = pd.to_datetime(hist_df['closed_at'], errors='coerce')
                hist_df = hist_df.sort_values('closed_at')
                hist_df['cum_pnl'] = hist_df['pnl_usdt'].cumsum()
                cum_pnl_df = hist_df[['closed_at', 'cum_pnl']]
            # KPIs
            colA, colB, colC, colD = st.columns(4)
            colA.metric("Equity (USDT)", kpi(float(sub.get("equity", 0))))
            colB.metric("Realized PnL", kpi(total_pnl))
            open_count = len([t for t in sub.get("trades", []) if t.get("status") == "open"])
            colC.metric("Open Trades", str(open_count))
            colD.metric("Loss Streak", str(int(sub.get("loss_streak", 0))))
            # Additional KPIs
            colE, colF, colG, colH = st.columns(4)
            colE.metric("Total Closed Trades", total_trades)
            colF.metric("Win Rate (%)", f"{win_rate:.1f}")
            colG.metric("Avg Win (USDT)", kpi(avg_win))
            colH.metric("Avg Loss (USDT)", kpi(avg_loss))
            # Tabs
            tab1, tab2, tab3 = st.tabs(["Overview", "Trades & Analytics", "AI & Config"])
            with tab1:
                st.subheader("Current Market Selection")
                market = sub.get("market", {})
                if market:
                    colM1, colM2, colM3 = st.columns(3)
                    colM1.metric("Symbol", market.get('symbol', '-'))
                    colM2.metric("Signal", market.get('signal', '-').upper())
                    colM3.metric("Confidence", f"{market.get('conf', 0):.2f}")
                    colM4, colM5 = st.columns(2)
                    colM4.metric("Score", f"{market.get('score', 0):.2f}")
                    colM5.metric("Price", kpi(market.get('price', 0)))
                    with st.expander("Indicators"):
                        ind_df = pd.DataFrame(list(market.get('indicators', {}).items()), columns=['Indicator', 'Value'])
                        st.dataframe(ind_df)
                else:
                    st.info("No current market pick (signal=hold or paused).")
                st.subheader("Risk Plan")
                risk = sub.get("risk", {})
                if risk:
                    colR1, colR2, colR3 = st.columns(3)
                    colR1.metric("Units", kpi(risk.get('units', 0)))
                    colR2.metric("Leverage", f"{risk.get('leverage', 0):.1f}x")
                    colR3.metric("Risk %", f"{risk.get('risk_pct', 0)*100:.2f}%")
                    colR4, colR5 = st.columns(2)
                    colR4.metric("TP Mult", f"{risk.get('tp_mult', 0):.1f}")
                    colR5.metric("SL Mult", f"{risk.get('sl_mult', 0):.1f}")
                else:
                    st.info("No risk plan (no trade candidate or paused).")
                st.subheader("Latest AI Decision")
                ai = market.get("ai", {})
                if ai:
                    st.metric("AI Signal", ai.get('signal', '-').upper())
                    st.metric("AI Confidence", f"{ai.get('conf', 0):.2f}")
                    st.write("**Reason:**", ai.get('reason', ''))
                    with st.expander("AI Weights"):
                        weights_df = pd.DataFrame(list(ai.get('weights', {}).items()), columns=['Indicator', 'Weight'])
                        st.dataframe(weights_df)
                else:
                    ai_log = sub.get("ai_log", [])
                    if ai_log:
                        last_ai = ai_log[-1].get('ai', {})
                        st.metric("AI Signal", last_ai.get('signal', '-').upper())
                        st.metric("AI Confidence", f"{last_ai.get('conf', 0):.2f}")
                        st.write("**Reason:**", last_ai.get('reason', ''))
                        with st.expander("AI Weights"):
                            weights_df = pd.DataFrame(list(last_ai.get('weights', {}).items()), columns=['Indicator', 'Weight'])
                            st.dataframe(weights_df)
                    else:
                        st.info("No AI outputs yet.")
            with tab2:
                st.subheader("Open Trades")
                open_trades = [t for t in sub.get("trades", []) if t.get("status") == "open"]
                df_open = df_from_trades(open_trades)
                st.dataframe(df_open, use_container_width=True, height=200)
                st.subheader("Recent Closed Trades")
                hist_show = pd.DataFrame([
                    {
                        "symbol": h.get("symbol"),
                        "tf": h.get("tf"),
                        "signal": h.get("signal"),
                        "entry": h.get("entry"),
                        "exit": h.get("exit"),
                        "pnl_usdt": h.get("pnl_usdt"),
                        "opened_at": h.get("opened_at"),
                        "closed_at": h.get("closed_at"),
                    } for h in sub.get("history", [])
                ])
                st.dataframe(hist_show, use_container_width=True, height=200)
                if not hist_df.empty:
                    st.subheader("Trades Analytics")
                    # Pie chart
                    fig_pie = px.pie(names=['Wins', 'Losses'], values=[wins, total_trades - wins], title="Win/Loss Distribution")
                    st.plotly_chart(fig_pie, use_container_width=True)
                    # Cumulative PnL
                    fig_cum = px.line(cum_pnl_df, x='closed_at', y='cum_pnl', title="Cumulative PnL Over Time")
                    st.plotly_chart(fig_cum, use_container_width=True)
                else:
                    st.info("No closed trades for analytics.")
            with tab3:
                st.subheader("Current Config")
                config = sub.get("config", {})
                if config:
                    st.json(config)
                else:
                    st.info("No config available.")
                st.subheader("AI Logs")
                ai_log = sub.get("ai_log", [])
                if ai_log:
                    ai_df = pd.DataFrame(ai_log[-20:][::-1])
                    st.dataframe(ai_df, use_container_width=True, height=300)
                else:
                    st.info("No AI logs yet.")
                # Evolution suggestions
                evo_logs = [log for log in ai_log if log.get('type') == 'evolution']
                if evo_logs:
                    st.subheader("Evolution History")
                    for evo in evo_logs[-5:][::-1]:
                        st.write(f"**Timestamp:** {evo['ts']}")
                        st.write("**Analysis of Losses/Trades:**")
                        st.write(evo.get('analysis', 'No analysis provided.'))
                        st.write("**Reason for Changes:**", evo['reason'])
                        with st.expander("Config Changes"):
                            st.write("Old Config:")
                            st.json(evo['old_config'])
                            st.write("New Config:")
                            st.json(evo['new_config'])
                else:
                    st.info("No evolution suggestions yet.")

st.markdown("---")
st.caption(f"Last refresh: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
