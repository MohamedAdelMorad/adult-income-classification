"""Project-wide paths and constants."""
import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)

DATA_DIR = os.path.join(PROJECT_DIR, "data")
RAW_CSV = os.path.join(DATA_DIR, "raw", "adult_raw.csv")
CLEAN_CSV = os.path.join(DATA_DIR, "clean", "adult_clean.csv")
FIG_DIR = os.path.join(PROJECT_DIR, "figures")
MODEL_DIR = os.path.join(PROJECT_DIR, "report", "model")
RESULTS_JSON = os.path.join(PROJECT_DIR, "report", "results.json")

for _d in (os.path.dirname(RAW_CSV), os.path.dirname(CLEAN_CSV), FIG_DIR, MODEL_DIR):
    os.makedirs(_d, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "income"
POSITIVE_LABEL = ">50K"

# Columns dropped during preprocessing, with the reason kept in one place.
DROP_COLUMNS = {
    "fnlwgt": "Census sampling weight, not an attribute of the person; keeping it invites spurious signal.",
    "education-num": "Perfectly redundant with the education label (one ordinal code per level).",
}

NUMERIC_FEATURES = ["age", "capital-gain", "capital-loss", "hours-per-week",
                    "has_capital_gain", "log_capital_net"]
CATEGORICAL_FEATURES = ["workclass", "education", "marital-status", "occupation",
                        "relationship", "race", "sex", "native-country"]

PALETTE = {
    "primary": "#1f3b73",
    "accent": "#e07a1f",
    "muted": "#8a94a6",
    "green": "#2a7f62",
    "red": "#b3382c",
    "grid": "#dde2ea",
}
