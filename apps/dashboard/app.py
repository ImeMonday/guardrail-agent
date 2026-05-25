import logging
import warnings
import os

warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
logging.getLogger("streamlit.watcher.local_sources_watcher").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
import time
import pandas as pd
from sqlalchemy import create_engine, text

from apps.analytics.drift_engine import VectorDriftEngine
from apps.agents.risk_agent import RiskAssessmentAgent

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="GuardRail-Agent SecOps Center",
    page_icon="🛡️",
    layout="wide"
)


def get_db_engine():
    return create_engine(
        "postgresql+psycopg2://postgres:443302@localhost:5433/postgres"
    )


def fetch_dashboard_metrics() -> dict:
    try:
        engine = get_db_engine()
        with engine.connect() as conn:
            total_ingestions = pd.read_sql(
                text("SELECT COUNT(*) FROM transaction_ledger;"), conn
            ).iloc[0, 0]

            monitored_volume = pd.read_sql(
                text("SELECT COALESCE(SUM(amount), 0) FROM transaction_ledger;"), conn
            ).iloc[0, 0]

            elevated_risk = pd.read_sql(
                text("SELECT COUNT(*) FROM transaction_ledger WHERE risk_score > 0.50;"), conn
            ).iloc[0, 0]

        return {
            "total_ingestions": int(total_ingestions),
            "monitored_volume": float(monitored_volume),
            "elevated_risk": int(elevated_risk),
            "db_healthy": True
        }
    except Exception as e:
        logger.error(f"Dashboard metrics fetch failed: {e}")
        return {
            "total_ingestions": None,
            "monitored_volume": None,
            "elevated_risk": None,
            "db_healthy": False,
            "error": str(e)
        }


def fetch_ledger_dataframe() -> tuple:
    try:
        engine = get_db_engine()
        with engine.connect() as conn:
            df = pd.read_sql(
                text("SELECT * FROM transaction_ledger ORDER BY created_at DESC LIMIT 100;"),
                conn
            )
        return df, None
    except Exception as e:
        logger.error(f"Ledger dataframe fetch failed: {e}")
        return pd.DataFrame(), str(e)


if "drift_engine" not in st.session_state:
    try:
        st.session_state.drift_engine = VectorDriftEngine()
        st.session_state.drift_engine_error = None
    except Exception as e:
        st.session_state.drift_engine = None
        st.session_state.drift_engine_error = str(e)

if "risk_agent" not in st.session_state:
    try:
        st.session_state.risk_agent = RiskAssessmentAgent()
        st.session_state.risk_agent_error = None
    except Exception as e:
        st.session_state.risk_agent = None
        st.session_state.risk_agent_error = str(e)


st.markdown("## 🛡️ GuardRail-Agent SecOps Intelligence Center")
st.markdown("#### Real-time Ingestion Metrics & Production MLOps Monitoring")

metrics = fetch_dashboard_metrics()

if not metrics["db_healthy"]:
    st.warning(
        f"⚠️ Database connection unavailable. Live metrics cannot be displayed. "
        f"Error: {metrics.get('error', 'Unknown')}"
    )
else:
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Total Processed Ingestions",
            value=f"{metrics['total_ingestions']:,}"
        )
    with col2:
        st.metric(
            label="Total Monitored Capital Volume",
            value=f"${metrics['monitored_volume']:,.2f}"
        )
    with col3:
        st.metric(
            label="Elevated Risk Transactions",
            value=metrics["elevated_risk"]
        )

psi_index = 0.0
psi_sample_count = 0
if st.session_state.drift_engine is not None:
    try:
        psi_index, psi_sample_count = st.session_state.drift_engine.calculate_current_psi()
    except Exception as e:
        st.warning(f"PSI calculation unavailable: {e}")
else:
    st.warning(
        f"Drift engine failed to initialize: "
        f"{st.session_state.get('drift_engine_error', 'Unknown error')}"
    )

if psi_index == 0.0:
    st.success("✅ [SYSTEM HEALTHY] Embedding Space Stable. PSI Index: 0.0000")
elif psi_index < 0.1:
    st.success(f"✅ [SYSTEM HEALTHY] Minimal Semantic Shifts. PSI Index: {psi_index:.4f}")
elif psi_index < 0.2:
    st.warning(f"⚠️ [DRIFT DETECTED] Moderate Distribution Variance. PSI Index: {psi_index:.4f}")
else:
    st.error(f"🚨 [CRITICAL ANOMALY] Action Required: High Distribution Drift! PSI Index: {psi_index:.4f}")

if psi_sample_count < 20:
    st.caption(
        f"ℹ️ PSI Statistical Note: Index computed on {psi_sample_count} transactions. "
        f"PSI requires 20+ samples for statistical stability. "
        f"High index values at low volume are expected as the distribution has not yet converged."
    )

st.write("---")
st.subheader("Transaction Flow Audit Log")

df, df_error = fetch_ledger_dataframe()

if df_error:
    st.error(f"Failed to load audit log: {df_error}")
elif df.empty:
    st.info("No transactions recorded yet. Fire test requests to populate the ledger.")
else:
    display_cols = [
        col for col in
        ["id", "user_id", "amount", "risk_score", "risk_level", "compliance_verified",
         "execution_status", "created_at", "prompt"]
        if col in df.columns
    ]
    st.dataframe(df[display_cols], width="stretch")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### Capital by Risk Classification")
        if "risk_level" in df.columns and "amount" in df.columns:
            chart_data = df.groupby("risk_level")["amount"].sum().reset_index()
            st.bar_chart(data=chart_data, x="risk_level", y="amount", width="stretch")

    with col_right:
        st.markdown("### Risk Score Distribution")
        if "risk_score" in df.columns:
            score_bins = pd.cut(
                df["risk_score"],
                bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
                labels=["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
            ).value_counts().sort_index().reset_index()
            score_bins.columns = ["score_range", "count"]
            st.bar_chart(data=score_bins, x="score_range", y="count", width="stretch")

st.write("---")
st.subheader("Interactive Ingestion Test Gate")

if st.session_state.risk_agent is None:
    st.error(
        f"Risk agent failed to initialize: "
        f"{st.session_state.get('risk_agent_error', 'Unknown error')}. "
        f"Interactive testing is unavailable."
    )
else:
    user_input = st.text_input("Simulate payload prompt message injection:")

    if user_input:
        with st.spinner("Analyzing semantics via XGBoost Pipeline..."):
            try:
                evaluation = st.session_state.risk_agent.assess_risk(user_input)

                res_col1, res_col2 = st.columns(2)
                res_col1.json(evaluation)

                if evaluation.get("action") == "ESCALATE_TO_SECOPS":
                    res_col2.error(
                        "❌ Operational Payload Flagged: Blocked by GuardRail Framework Policy Rules."
                    )
                else:
                    res_col2.success(
                        "✅ Operational Payload Cleared: Transaction routing authorized."
                    )
            except Exception as e:
                st.error(f"Risk assessment failed: {e}")

time.sleep(4)
st.rerun()