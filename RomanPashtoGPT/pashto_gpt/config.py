"""Paths and hyperparameters shared across the project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_CHECKPOINT = CHECKPOINTS_DIR / "pashto_gpt.pt"
LEGACY_CHECKPOINT = CHECKPOINTS_DIR / "pashto_gpt_old.pt"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TRAINING_HISTORY_PATH = OUTPUTS_DIR / "training_history.json"

SEED = 42
COLUMN = "Transliteration"

# Model architecture (must match the saved checkpoints).
BLOCK_SIZE = 128
N_LAYER = 4
N_HEAD = 4
N_EMBD = 128
DROPOUT = 0.2

# Training.
BATCH_SIZE = 32
LR = 3e-4
MAX_STEPS = 3000
EVAL_EVERY = 250
EVAL_BATCH_SIZE = 32
PATIENCE_EVALS = 6
