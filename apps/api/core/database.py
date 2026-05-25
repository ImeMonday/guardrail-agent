import os
import psycopg2

def get_db_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        database=os.getenv("POSTGRES_DB", "postgres"),
        user=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", "443302"),
        port=os.getenv("POSTGRES_PORT", "5433")
    )

def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS compliance_filters (
            id SERIAL PRIMARY KEY,
            phrase TEXT NOT NULL,
            embedding vector(384) NOT NULL
        );
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS transaction_ledger (
            id SERIAL PRIMARY KEY,
            user_id VARCHAR(50) NOT NULL,
            prompt TEXT NOT NULL,
            amount NUMERIC(15, 2) NOT NULL,
            risk_level VARCHAR(20) NOT NULL,
            compliance_verified BOOLEAN NOT NULL,
            ledger_reference VARCHAR(50),
            execution_status VARCHAR(20) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()
    cur.close()
    conn.close()