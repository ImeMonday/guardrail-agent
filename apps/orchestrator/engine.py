from apps.orchestrator.agents import RiskAssessmentAgent, ComplianceAuditorAgent, TreasuryAgent

class FinancialWorkflowEngine:
    def __init__(self):
        self.agents = {
            "risk": RiskAssessmentAgent(),
            "compliance": ComplianceAuditorAgent(),
            "treasury": TreasuryAgent()
        }

    def process_transaction(self, tx_data: dict) -> dict:
        state = {
            "user_id": tx_data["user_id"],
            "prompt": tx_data["prompt"],
            "amount": tx_data["amount"],
            "risk_level": "unassessed",
            "compliance_verified": False,
            "ledger_reference": None,
            "execution_status": "initialized",
            "next_step": "risk"
        }
        while state["next_step"] != "complete":
            current_node = state["next_step"]
            agent = self.agents.get(current_node)
            if not agent:
                break
            state = agent.execute(state)
        return state