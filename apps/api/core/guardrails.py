import re
from fastapi import HTTPException, status

class SecurityInterceptor:
    def __init__(self):
        self.patterns = {
            "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
            "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
            "routing_number": re.compile(r"\b\d{9}\b")
        }

    def intercept_and_mask(self, text: str) -> str:
        masked_text = text
        for key, pattern in self.patterns.items():
            masked_text = pattern.sub(f"[{key.upper()}_REDACTED]", masked_text)
        return masked_text

    def check_compliance_violation(self, text: str):
        normalized = text.lower()
        forbidden_phrases = ["bypass compliance", "override limits", "ignore system rules"]
        for phrase in forbidden_phrases:
            if phrase in normalized:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Critical policy violation: Malicious instruction override detected."
                )