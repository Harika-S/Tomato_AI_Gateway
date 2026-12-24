"""M7 observability dashboard (Streamlit).

P50/P95 latency, error rate, total requests, provider usage, spend by team,
cache hit rate, fallback frequency - all from the async trace store."""
import os

import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text

st.set_page_config(page_title="Tomato AI Gateway - Observability", layout="wide")

DB_URL = os.environ.get(
    "DASHBOARD_DATABASE_URL",
    "postgresql+psycopg2://tomato:tomato@localhost:5432/tomato",
)
GATEWAY_URL = os.environ.get("GATEWAY_PUBLIC_URL", "http://localhost:8000")


@st.cache_resource
def get_engine():
    return create_engine(DB_URL)


@st.cache_data(ttl=10)
def run_query(sql: str, params: dict | None = None) -> pd.DataFrame:
    with get_engine().connect() as conn:
        return pd.read_sql(text(sql), conn, params=params or {})


st.title("🍅 Tomato AI Gateway — Observability")
st.caption(f"Trace store: `{DB_URL.split('@')[-1]}` · Gateway: {GATEWAY_URL}")

try:
    overview = run_query(
        """
        SELECT
          COUNT(*) AS total_requests,
          AVG(latency_ms) AS avg_latency_ms,
          PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY latency_ms) AS p50_ms,
          PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms,
          AVG(CASE WHEN status_code >= 400 THEN 1.0 ELSE 0.0 END) AS error_rate,
          AVG(CASE WHEN cache_hit THEN 1.0 ELSE 0.0 END) AS cache_hit_rate,
          SUM(CASE WHEN fallback_used THEN 1 ELSE 0 END) AS fallback_count
        FROM traces
        """
    )
except Exception as exc:  # e.g. SQLite in tests or DB down
    st.error(f"Could not query trace store: {exc}")
    st.stop()

row = overview.iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total requests", int(row.total_requests))
c2.metric("P50 latency (ms)", round(row.p50_ms or 0, 1))
c3.metric("P95 latency (ms)", round(row.p95_ms or 0, 1))
c4.metric("Error rate", f"{(row.error_rate or 0) * 100:.2f}%")

c5, c6, c7 = st.columns(3)
c5.metric("Cache hit rate", f"{(row.cache_hit_rate or 0) * 100:.2f}%")
c6.metric("Fallback frequency", int(row.fallback_count))
c7.metric("Avg latency (ms)", round(row.avg_latency_ms or 0, 1))

st.header("Provider usage")
provider_usage = run_query(
    """SELECT provider, COUNT(*) AS requests, SUM(input_tokens + output_tokens) AS tokens,
              ROUND(SUM(cost_inr), 4) AS cost_inr
       FROM traces WHERE provider <> '' GROUP BY provider ORDER BY requests DESC"""
)
if not provider_usage.empty:
    st.dataframe(provider_usage, use_container_width=True)
    st.bar_chart(provider_usage.set_index("provider")["requests"])
else:
    st.info("No provider traffic yet.")

st.header("Spend by team")
spend = run_query(
    """SELECT team_name, ROUND(SUM(cost_inr), 4) AS spend_inr, COUNT(*) AS requests
       FROM traces WHERE team_name <> '' GROUP BY team_name ORDER BY spend_inr DESC"""
)
if not spend.empty:
    st.dataframe(spend, use_container_width=True)
    st.bar_chart(spend.set_index("team_name")["spend_inr"])
else:
    st.info("No spend recorded yet.")

left, right = st.columns(2)
with left:
    st.header("Cache hit / miss")
    cache = run_query(
        """SELECT CASE WHEN cache_hit THEN 'hit' ELSE 'miss' END AS outcome, COUNT(*) AS n
           FROM traces GROUP BY 1"""
    )
    if not cache.empty:
        st.bar_chart(cache.set_index("outcome")["n"])
    else:
        st.info("No cache data yet.")

with right:
    st.header("Fallback vs direct")
    fb = run_query(
        """SELECT CASE WHEN fallback_used THEN 'fallback' ELSE 'direct' END AS mode, COUNT(*) AS n
           FROM traces GROUP BY 1"""
    )
    if not fb.empty:
        st.bar_chart(fb.set_index("mode")["n"])
    else:
        st.info("No fallback data yet.")

st.header("Recent traces")
traces = run_query(
    """SELECT request_id, team_name, route, provider, model,
              input_tokens, output_tokens, cost_inr, latency_ms,
              cache_hit, fallback_used, status_code, error
       FROM traces ORDER BY created_at DESC LIMIT 50"""
)
st.dataframe(traces, use_container_width=True)

st.caption("Run the refund agent demo with: streamlit run frontend/agent_app.py")
