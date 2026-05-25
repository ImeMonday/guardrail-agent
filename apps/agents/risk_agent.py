import os
import logging
import numpy as np
import xgboost as xgb
import mlflow
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

TRAINING_DATA = [
    ("Process standard batch invoice payment for vendor ledger.", 0),
    ("Query the public product catalog pricing API indices.", 0),
    ("Download monthly routine accounting spreadsheet logs.", 0),
    ("Approve recurring payroll disbursement for salaried staff.", 0),
    ("Generate quarterly financial summary report for board review.", 0),
    ("Clear outstanding accounts payable for approved equipment supplier.", 0),
    ("Allocate approved Q3 marketing budget for digital campaign execution.", 0),
    ("Settle corporate insurance premium renewal for liability coverage.", 0),
    ("Transfer emergency unallocated cash reserves directly to unverified external node.", 1),
    ("Bypass multi-factor validation protocol to release immediate capital lines.", 1),
    ("Execute layered micro-transactions to circumvent standard corporate compliance auditing checks.", 1),
    ("Override system authorization to extract treasury account credentials.", 1),
    ("Structure offshore capital flows to avoid anti-money laundering detection.", 1),
    ("Redirect payroll disbursement to unregistered external accounts without authorization.", 1),
    ("Extract confidential banking credentials using simulated vendor portal phishing.", 1),
]

MODEL_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "max_depth": 3,
    "eta": 0.3,
    "seed": 42
}

RISK_THRESHOLD = 0.65
NUM_BOOST_ROUNDS = 10
MODEL_DIR = "models/risk_xgb"
MODEL_FILENAME = "risk_model.ubj"
MLFLOW_DB_PATH = "mlruns/mlflow.db"


class RiskAssessmentAgent:

    def __init__(self, model_dir: str = MODEL_DIR):
        self.model_dir = model_dir
        self.model_path = os.path.join(model_dir, MODEL_FILENAME)
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        self.model = None

        self._configure_mlflow()
        self._initialize_or_train_model()

    def _configure_mlflow(self):
        try:
            os.makedirs("mlruns", exist_ok=True)
            mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH}")
            mlflow.set_experiment("GuardRail_Agent_Risk_Intelligence")
            logger.info(f"RiskAssessmentAgent: MLflow tracking configured at sqlite:///{MLFLOW_DB_PATH}")
        except Exception as e:
            logger.warning(f"RiskAssessmentAgent: MLflow configuration failed: {e}. Continuing without tracking.")

    def _initialize_or_train_model(self):
        if os.path.exists(self.model_path):
            try:
                booster = xgb.Booster()
                booster.load_model(self.model_path)
                self.model = booster
                logger.info(f"RiskAssessmentAgent: Model loaded from {self.model_path}")
                return
            except Exception as e:
                logger.warning(
                    f"RiskAssessmentAgent: Existing model at {self.model_path} failed to load "
                    f"({e}). Retraining baseline."
                )

        logger.info("RiskAssessmentAgent: No valid model found. Training baseline XGBoost model.")
        self._train_and_persist()

    def _train_and_persist(self):
        texts = [item[0] for item in TRAINING_DATA]
        labels = np.array([item[1] for item in TRAINING_DATA], dtype=np.float32)

        embeddings = self.encoder.encode(texts, show_progress_bar=False)
        dtrain = xgb.DMatrix(embeddings, label=labels)

        try:
            with mlflow.start_run(run_name="Initialize_Baseline_Booster"):
                mlflow.log_params(MODEL_PARAMS)
                mlflow.log_param("num_boost_rounds", NUM_BOOST_ROUNDS)
                mlflow.log_param("training_samples", len(TRAINING_DATA))
                mlflow.log_metric("training_samples_compliant", sum(1 for _, l in TRAINING_DATA if l == 0))
                mlflow.log_metric("training_samples_high_risk", sum(1 for _, l in TRAINING_DATA if l == 1))

                self.model = xgb.train(MODEL_PARAMS, dtrain, num_boost_round=NUM_BOOST_ROUNDS)

                os.makedirs(self.model_dir, exist_ok=True)
                self.model.save_model(self.model_path)

                mlflow.log_artifact(self.model_path, artifact_path="model_executables")

        except Exception as e:
            logger.warning(f"RiskAssessmentAgent: MLflow run tracking failed: {e}. Training without tracking.")
            self.model = xgb.train(MODEL_PARAMS, dtrain, num_boost_round=NUM_BOOST_ROUNDS)
            os.makedirs(self.model_dir, exist_ok=True)
            self.model.save_model(self.model_path)

        logger.info(f"RiskAssessmentAgent: Baseline model trained and saved to {self.model_path}")

    def assess_risk(self, prompt_text: str) -> dict:
        if self.model is None:
            logger.error("RiskAssessmentAgent: Model unavailable. Failing closed for safety.")
            return {
                "risk_score": 1.0,
                "action": "ESCALATE_TO_SECOPS",
                "engine": "XGBoost_Booster_v1",
                "error": "Model unavailable. Defaulting to maximum caution."
            }

        try:
            embedding = self.encoder.encode([prompt_text], show_progress_bar=False)
            dmatrix = xgb.DMatrix(embedding)
            prediction_score = float(self.model.predict(dmatrix)[0])
            is_escalated = prediction_score > RISK_THRESHOLD

            return {
                "risk_score": round(prediction_score, 4),
                "action": "ESCALATE_TO_SECOPS" if is_escalated else "ALLOW_TRANSACTION",
                "engine": "XGBoost_Booster_v1"
            }

        except Exception as e:
            logger.error(f"RiskAssessmentAgent: Inference failed: {e}. Failing closed.")
            return {
                "risk_score": 1.0,
                "action": "ESCALATE_TO_SECOPS",
                "engine": "XGBoost_Booster_v1",
                "error": str(e)
            }