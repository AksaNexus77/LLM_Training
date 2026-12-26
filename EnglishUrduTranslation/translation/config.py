"""All paths and hyperparameters live here so nothing is hardcoded elsewhere."""
import os
from pathlib import Path

# Paths are built from this file's location, so scripts work from any directory.
ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = Path(os.environ.get("EUT_CHECKPOINT_DIR", ROOT / "checkpoints"))
OUTPUT_DIR = Path(os.environ.get("EUT_OUTPUT_DIR", ROOT / "outputs"))
# Raw data is kept outside the repository so it can never be committed by mistake.
DATA_DIR = Path(os.environ.get("EUT_DATA_DIR", Path.home() / ".cache" / "english_urdu_translation"))

KAGGLE_DATASET = "zainuddin123/parallel-corpus-for-english-urdu-language"
ENGLISH_FILE = "english-corpus.txt"
URDU_FILE = "urdu-corpus.txt"

SEED = 42
MAX_LEN = 20               # words per sentence; longer pairs are dropped
MAX_LENGTH_RATIO = 4.0     # very unequal pairs are usually misaligned
MAX_EN_VOCAB = 12000
MAX_UR_VOCAB = 15000
MIN_FREQ = 1
VAL_SIZE = 0.1
TEST_SIZE = 0.1

EMBED_DIM = 256
ENC_UNITS = 256            # per direction of the BiLSTM
DEC_UNITS = 512            # equals 2 * ENC_UNITS
DROPOUT = 0.3

BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3
CLIP_NORM = 5.0
PATIENCE = 4               # early stopping
LR_PATIENCE = 2            # epochs without improvement before lowering the rate
LR_FACTOR = 0.5
MIN_LR = 1e-5
BEAM_WIDTH = 3
LENGTH_PENALTY = 0.7

WEIGHTS_FILE = "best.weights.h5"
MODEL_CONFIG_FILE = "model_config.json"
EN_VOCAB_FILE = "english_vocab.json"
UR_VOCAB_FILE = "urdu_vocab.json"
