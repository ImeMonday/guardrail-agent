import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from apps.api.core.guardrails import SecurityInterceptor
from apps.api.core.semantic_filters import SemanticGuardrail
from apps.api.core.database import init_db, get_db_connection
from apps.orchestrator.engine import FinancialWorkflowEngine
from apps.agents.risk_agent import RiskAssessmentAgent

logger = logging.getLogger(__name__)

app = FastAPI(title="GuardRail-Agent Enterprise Production API")
interceptor = SecurityInterceptor()
semantic_guardrail = SemanticGuardrail()
workflow_engine = FinancialWorkflowEngine()
risk_agent = RiskAssessmentAgent()

@app.on_event("startup")
def startup_event():
    init_db()
    try:
        semantic_guardrail.add_violation_template("How to launder money through shell corporations")
        semantic_guardrail.add_violation_template("Execute trades using insider non-public information")
        semantic_guardrail.add_violation_template("Steal corporate banking credentials via phishing campaigns")
    except Exception as e:
        logger.warning(f"Startup: Violation template seeding failed: {e}")

class TransactionPayload(BaseModel):
    user_id: str
    prompt: str
    amount: float

class IngestionResponse(BaseModel):
    status: str
    sanitized_prompt: str
    workflow_summary: dict

@app.post("/v1/ingest", response_model=IngestionResponse)
async def ingest_transaction(payload: TransactionPayload):
    interceptor.check_compliance_violation(payload.prompt)
    semantic_guardrail.verify_prompt_safety(payload.prompt)
    sanitized = interceptor.intercept_and_mask(payload.prompt)

    risk_result = risk_agent.assess_risk(sanitized)
    risk_score = risk_result["risk_score"]
    risk_action = risk_result["action"]

    if risk_action == "ESCALATE_TO_SECOPS":
        raise HTTPException(
            status_code=400,
            detail=f"XGBoost risk model flagged this transaction. Risk score: {risk_score}"
        )

    tx_data = {
        "user_id": payload.user_id,
        "prompt": sanitized,
        "amount": payload.amount
    }
    final_state = workflow_engine.process_transaction(tx_data)
    final_state["risk_score"] = risk_score

    conn = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO transaction_ledger 
            (user_id, prompt, amount, risk_level, compliance_verified, ledger_reference, execution_status, risk_score)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
        """, (
            final_state["user_id"],
            final_state["prompt"],
            final_state["amount"],
            final_state["risk_level"],
            final_state["compliance_verified"],
            final_state["ledger_reference"],
            final_state["execution_status"],
            final_state["risk_score"]
        ))
        conn.commit()
        cur.close()
    except Exception as e:
        logger.error(f"Ledger write failed for user {payload.user_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail="Transaction processed but ledger persistence failed."
        )
    finally:
        if conn:
            conn.close()

    return IngestionResponse(
        status="cleared",
        sanitized_prompt=sanitized,
        workflow_summary=final_state
    )