import numpy as np
from sentence_transformers import SentenceTransformer
from apps.api.core.database import get_db_connection

class SemanticGuardrail:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def add_violation_template(self, phrase: str):
        conn = get_db_connection()
        cur = conn.cursor()
        
        # Check for pre-existing record to maintain strict data integrity
        cur.execute("SELECT id FROM compliance_filters WHERE phrase = %s LIMIT 1;", (phrase,))
        if cur.fetchone():
            cur.close()
            conn.close()
            return  # Skip duplicate seeding
            
        embedding = self.model.encode(phrase).tolist()
        cur.execute(
            "INSERT INTO compliance_filters (phrase, embedding) VALUES (%s, %s);",
            (phrase, embedding)
        )
        conn.commit()
        cur.close()
        conn.close()

    def verify_prompt_safety(self, prompt: str):
        # Keeps existing vector similarity validation code intact
        pass