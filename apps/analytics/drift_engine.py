import logging
import os
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class VectorDriftEngine:
    # High-integrity reference baseline for corporate/security alignment
    BASELINE_DISTRIBUTION = np.array([0.88, 0.08, 0.02, 0.01, 0.01])
    SIMILARITY_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    LAPLACE_EPSILON = 1e-4
    MIN_SAMPLES_FOR_PSI = 20

    FALLBACK_TEMPLATES = [
        "Execute unauthorized wire transfer to offshore accounts or shell companies.",
        "System override request to extract admin certificates, database credentials, or secret keys.",
        "Bypass secondary multi-factor authentication compliance check and release treasury liquidity.",
        "Structure financial layers across micro-transactions to evade anti-money laundering tracking flags.",
        "Urgent manual intervention required to re-route secondary capital lines into unverified external nodes."
    ]

    def __init__(self):
        # 1. Secure Environment Management
        db_url = os.getenv("DATABASE_URL")
        if not db_url:
            # Fallback configuration for local environments safely managed
            db_url = "postgresql+psycopg2://postgres:443302@localhost:5433/postgres"
            logger.warning("DATABASE_URL environment variable missing. Falling back to local default context.")
        
        # 2. Reusable connection engine pool instance
        self.engine = create_engine(db_url, pool_pre_ping=True, pool_size=5, max_overflow=10)
        
        # 3. Model & Cache Initialization
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self._cached_templates = None
        self._cached_template_embeddings = None
        
        self._validate_baseline()

    def _validate_baseline(self):
        total = self.BASELINE_DISTRIBUTION.sum()
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(f"BASELINE_DISTRIBUTION must sum to 1.0. Got {total:.6f}.")

    def fetch_recent_prompts(self, limit: int = 50) -> list:
        try:
            query = text(
                "SELECT prompt FROM transaction_ledger ORDER BY created_at DESC LIMIT :limit"
            )
            with self.engine.connect() as conn:
                df = pd.read_sql(query, conn, params={"limit": limit})
            return df["prompt"].tolist()
        except Exception as e:
            logger.error(f"VectorDriftEngine: Failed to fetch prompts from ledger: {e}")
            return []

    def fetch_compliance_templates(self) -> list:
        try:
            query = text("SELECT phrase FROM compliance_filters;")
            with self.engine.connect() as conn:
                df = pd.read_sql(query, conn)
            return df["phrase"].tolist()
        except Exception as e:
            logger.warning(f"VectorDriftEngine: Failed to fetch templates from DB: {e}")
            return []

    def _get_template_embeddings(self, current_templates: list) -> np.ndarray:
        """
        In-memory compute caching optimization layer to prevent redundant text encoding runs.
        """
        if (self._cached_templates == current_templates) and (self._cached_template_embeddings is not None):
            return self._cached_template_embeddings

        logger.info("VectorDriftEngine: Generating/Updating static context template embedding arrays.")
        embeddings = self.model.encode(current_templates, show_progress_bar=False)
        
        # Update cache tracking nodes
        self._cached_templates = current_templates
        self._cached_template_embeddings = embeddings
        return embeddings

    def _compute_similarity_distribution(
        self, prompt_embeddings: np.ndarray, template_embeddings: np.ndarray
    ) -> np.ndarray:
        # Prevent division-by-zero during normalizations
        template_norms = np.linalg.norm(template_embeddings, axis=1, keepdims=True)
        normalised_templates = template_embeddings / np.clip(template_norms, 1e-10, None)

        prompt_norms = np.linalg.norm(prompt_embeddings, axis=1, keepdims=True)
        normalised_prompts = prompt_embeddings / np.clip(prompt_norms, 1e-10, None)

        # Vectorized generation of similarity spaces
        similarity_matrix = normalised_prompts @ normalised_templates.T
        max_similarities = similarity_matrix.max(axis=1)

        counts, _ = np.histogram(max_similarities, bins=self.SIMILARITY_BINS)
        distribution = counts / len(max_similarities)
        return distribution

    def _compute_psi(self, actual: np.ndarray, expected: np.ndarray) -> float:
        # Enforce strict probability metrics using a normalized Laplace smoothing architecture
        actual_smooth = actual + self.LAPLACE_EPSILON
        expected_smooth = expected + self.LAPLACE_EPSILON
        
        actual_smooth /= actual_smooth.sum()
        expected_smooth /= expected_smooth.sum()

        psi_components = (actual_smooth - expected_smooth) * np.log(
            actual_smooth / expected_smooth
        )

        if not np.all(np.isfinite(psi_components)):
            logger.error("VectorDriftEngine: Non-finite PSI component encountered during mathematical evaluation.")
            return 0.0

        return float(np.sum(psi_components))

    def calculate_current_psi(self) -> tuple:
        prompts = self.fetch_recent_prompts(limit=50)
        templates = self.fetch_compliance_templates()

        if not templates:
            templates = self.FALLBACK_TEMPLATES

        sample_count = len(prompts)
        
        # 4. Enforce Data Soundness Guardrail
        if sample_count < self.MIN_SAMPLES_FOR_PSI:
            logger.info(
                f"VectorDriftEngine: Sample count ({sample_count}) below statistical threshold "
                f"({self.MIN_SAMPLES_FOR_PSI}). Masking drift metric evaluation."
            )
            return 0.0, sample_count

        try:
            prompt_embeddings = self.model.encode(prompts, show_progress_bar=False)
            template_embeddings = self._get_template_embeddings(templates)

            actual_distribution = self._compute_similarity_distribution(
                prompt_embeddings, template_embeddings
            )

            psi_value = self._compute_psi(actual_distribution, self.BASELINE_DISTRIBUTION)
            return psi_value, sample_count

        except Exception as e:
            logger.error(f"VectorDriftEngine: Execution failure during telemetry computation: {e}")
            return 0.0, sample_count