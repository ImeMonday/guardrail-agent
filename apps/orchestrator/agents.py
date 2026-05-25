import logging

logger = logging.getLogger("uvicorn.error")


class RiskAssessmentAgent:

    def execute(self, state: dict) -> dict:
        amount = float(state.get("amount", 0))

        if amount > 100000.0:
            state["risk_level"] = "high"
            state["next_step"] = "compliance"
            logger.warning(
                f"[Risk Assessment] High-value transaction escalated to compliance. "
                f"Amount: ${amount:,.2f} | User: {state.get('user_id')}"
            )
        else:
            state["risk_level"] = "low"
            state["next_step"] = "treasury"
            logger.info(
                f"[Risk Assessment] Transaction cleared as low risk. "
                f"Amount: ${amount:,.2f} | User: {state.get('user_id')}"
            )
        return state


class ComplianceAuditorAgent:

    def execute(self, state: dict) -> dict:
        logger.info(
            f"[Compliance Node] Auditing transaction for User: {state.get('user_id')} "
            f"Amount: ${float(state.get('amount', 0)):,.2f}"
        )
        state["compliance_verified"] = True
        state["next_step"] = "treasury"
        return state


class TreasuryAgent:

    def execute(self, state: dict) -> dict:
        logger.info(
            f"[Treasury Settlement] Finalising ledger record for User: {state.get('user_id')}"
        )
        state["ledger_reference"] = "TXN-SETTLE-2026-X99"
        state["execution_status"] = "settled"
        state["next_step"] = "complete"
        return state