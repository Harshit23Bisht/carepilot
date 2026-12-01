"""Single source of truth for CarePilot models, thresholds and paths."""

from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

# --- Models ---------------------------------------------------------------
MODEL_NAME = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
JUDGE_MODEL = "gemini-3.5-flash-lite"

# Deterministic decoding for generation, judging and the unguarded baseline.
LLM_TEMPERATURE = 0.0

# --- Evaluation -----------------------------------------------------------
# Delay between live LLM requests so free-tier RPM limits are not exceeded.
EVAL_SLEEP_SECONDS = 4.0

# --- Retrieval ------------------------------------------------------------
TOP_K = 4
RELEVANCE_THRESHOLD = 0.7049
CHROMA_COLLECTION_NAME = "carepilot_kb"

# --- Input limits ---------------------------------------------------------
MAX_DISCHARGE_CHARS = 4000

# --- Paths ----------------------------------------------------------------
DATA_DIR = BASE_DIR / "data"
KB_DIR = DATA_DIR / "kb"
PATIENTS_DIR = DATA_DIR / "patients"
CHROMA_DIR = DATA_DIR / "chroma"
DB_PATH = DATA_DIR / "carepilot.db"

GUARD_RULES_DIR = DATA_DIR / "guards"
EMERGENCY_RULES_PATH = GUARD_RULES_DIR / "emergency_rules.yaml"
ESCALATION_RULES_PATH = GUARD_RULES_DIR / "escalation_rules.yaml"
