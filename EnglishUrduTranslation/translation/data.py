"""Download, clean, split and tokenize the English-Urdu corpus."""
import json
import re
import unicodedata
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

PAD, SOS, EOS, UNK = "<PAD>", "<SOS>", "<EOS>", "<UNK>"
SPECIALS = [PAD, SOS, EOS, UNK]          # ids 0, 1, 2, 3
PAD_ID, SOS_ID, EOS_ID, UNK_ID = range(4)

# Arabic keyboard letters that look like Urdu letters but have different codes.
URDU_CHAR_MAP = str.maketrans({"\u064a": "\u06cc", "\u0649": "\u06cc",
                               "\u0643": "\u06a9", "\u0647": "\u06c1"})


def download_dataset(force=False):
    """Download and extract the Kaggle dataset. Returns the folder holding it."""
    raw = config.DATA_DIR
    raw.mkdir(parents=True, exist_ok=True)
    if not force and list(raw.rglob(config.ENGLISH_FILE)):
        print(f"Using cached dataset in {raw}")
        return raw
    try:
        # Imported here because the kaggle package checks credentials on import.
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(config.KAGGLE_DATASET, path=str(raw), force=force, unzip=False)
    except (Exception, SystemExit) as error:
        raise RuntimeError(
            "Kaggle download failed. Check your internet connection and API token "
            f"(see README, 'Kaggle authentication'). Details: {error}") from error
    for archive in raw.glob("*.zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(raw)
    return raw


def _read_lines(path):
    # split("\n"), not splitlines(): splitlines also breaks on rare Unicode
    # separators, which would silently shift the alignment of the two files.
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    return text.rstrip("\n").split("\n")


def load_raw_pairs():
    """Return a DataFrame with columns 'english' and 'urdu'."""
    raw = download_dataset()
    english = sorted(raw.rglob(config.ENGLISH_FILE))
    urdu = sorted(raw.rglob(config.URDU_FILE))
    if not english or not urdu:
        found = [str(p.relative_to(raw)) for p in raw.rglob("*") if p.is_file()]
        raise FileNotFoundError(f"Expected {config.ENGLISH_FILE} and {config.URDU_FILE}. Found: {found}")
    en_lines, ur_lines = _read_lines(english[0]), _read_lines(urdu[0])
    if len(en_lines) != len(ur_lines):
        raise ValueError(f"Files are not aligned: {len(en_lines)} English lines and "
                         f"{len(ur_lines)} Urdu lines. Inspect them before training.")
    return pd.DataFrame({"english": en_lines, "urdu": ur_lines})


def normalize_english(text):
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("\u2019", "'")
    # words (keeping don't, it's), numbers, and punctuation as separate tokens
    return " ".join(re.findall(r"[a-z]+(?:'[a-z]+)?|\d+|[.,?!]", text))


def normalize_urdu(text):
    text = unicodedata.normalize("NFC", str(text)).translate(URDU_CHAR_MAP)
    # remove zero-width marks, tatweel and short vowel marks
    text = re.sub(r"[\u200b-\u200f\ufeff\u0640\u064b-\u0652\u0670]", "", text)
    text = re.sub(r"([\u06d4\u061f\u060c\u061b.,?!:()\"'])", r" \1 ", text)
    # keep only the Arabic/Urdu blocks, digits and basic punctuation
    text = re.sub(r"[^\u0600-\u06ff\u0750-\u077f0-9.,?!\s]", " ", text)
    return " ".join(text.split())


def clean_pairs(frame):
    """Clean the pairs. Returns (clean_frame, statistics)."""
    stats = {"raw_rows": len(frame)}
    df = frame.dropna().copy()
    stats["missing_removed"] = len(frame) - len(df)
    df["english"] = df["english"].map(normalize_english)
    df["urdu"] = df["urdu"].map(normalize_urdu)

    en_len = df["english"].str.split().str.len()
    ur_len = df["urdu"].str.split().str.len()
    valid = (df["english"].str.contains("[a-z]") & df["urdu"].str.contains("[\u0621-\u06d3]")
             & (en_len <= config.MAX_LEN) & (ur_len <= config.MAX_LEN)
             & (en_len <= ur_len * config.MAX_LENGTH_RATIO)
             & (ur_len <= en_len * config.MAX_LENGTH_RATIO))
    stats["invalid_or_too_long_removed"] = int((~valid).sum())
    df = df[valid]

    before = len(df)
    # One translation per English sentence, so the same source sentence can
    # never appear in both training and test data.
    df = df.drop_duplicates(subset="english").reset_index(drop=True)
    stats["duplicate_english_removed"] = before - len(df)
    stats["clean_pairs"] = len(df)
    return df, stats


def split_data(df):
    """80% train, 10% validation, 10% test."""
    train, rest = train_test_split(df, test_size=config.VAL_SIZE + config.TEST_SIZE,
                                   random_state=config.SEED)
    val, test = train_test_split(rest, test_size=config.TEST_SIZE / (config.VAL_SIZE + config.TEST_SIZE),
                                 random_state=config.SEED)
    return [part.reset_index(drop=True) for part in (train, val, test)]


class Vocabulary:
    """Word <-> id mapping."""

    def __init__(self, words):
        self.idx2word = list(words)
        self.word2idx = {w: i for i, w in enumerate(self.idx2word)}

    @classmethod
    def build(cls, sentences, max_size):
        counts = Counter(w for s in sentences for w in s.split())
        common = [w for w, c in counts.most_common() if c >= config.MIN_FREQ]
        return cls(SPECIALS + common[: max_size - len(SPECIALS)])

    def __len__(self):
        return len(self.idx2word)

    def encode(self, sentence):
        return [self.word2idx.get(w, UNK_ID) for w in sentence.split()]

    def decode(self, ids):
        words = []
        for i in ids:
            if i == EOS_ID:
                break
            if i not in (PAD_ID, SOS_ID):
                words.append(self.idx2word[i])
        return " ".join(words)

    def save(self, path):
        path.write_text(json.dumps(self.idx2word, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text(encoding="utf-8")))


def pad(sequences, length):
    """Right-pad id lists with 0 into an array of shape (samples, length)."""
    out = np.full((len(sequences), length), PAD_ID, dtype="int32")
    for row, seq in enumerate(sequences):
        out[row, : len(seq[:length])] = seq[:length]
    return out


def make_arrays(df, en_vocab, ur_vocab):
    """Return (source, decoder_input, decoder_target)."""
    source = [en_vocab.encode(s) + [EOS_ID] for s in df["english"]]
    target = [ur_vocab.encode(s) for s in df["urdu"]]
    length = config.MAX_LEN + 1
    return (pad(source, length),
            pad([[SOS_ID] + t for t in target], length),   # what the decoder reads
            pad([t + [EOS_ID] for t in target], length))   # what it must predict


def _split_dir():
    return config.CHECKPOINT_DIR / "splits"


def prepare_data(limit=None):
    """Full pipeline: load, clean, split, build vocabularies, save everything."""
    df, stats = clean_pairs(load_raw_pairs())
    if limit:
        df = df.sample(min(limit, len(df)), random_state=config.SEED).reset_index(drop=True)
        stats["limit_used"] = len(df)
    if len(df) < 10:
        raise ValueError(f"Only {len(df)} usable pairs. Check the data files or raise --limit.")
    train, val, test = split_data(df)

    # Vocabularies come from the training split only (no data leakage).
    en_vocab = Vocabulary.build(train["english"], config.MAX_EN_VOCAB)
    ur_vocab = Vocabulary.build(train["urdu"], config.MAX_UR_VOCAB)

    _split_dir().mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(_split_dir() / f"{name}.csv", index=False, encoding="utf-8")
    en_vocab.save(config.CHECKPOINT_DIR / config.EN_VOCAB_FILE)
    ur_vocab.save(config.CHECKPOINT_DIR / config.UR_VOCAB_FILE)

    for lang in ("english", "urdu"):
        lengths = df[lang].str.split().str.len()
        stats[f"{lang}_mean_length"] = round(float(lengths.mean()), 2)
        stats[f"{lang}_95th_percentile_length"] = float(lengths.quantile(0.95))
    stats.update(train=len(train), validation=len(val), test=len(test),
                 english_vocab=len(en_vocab), urdu_vocab=len(ur_vocab))
    (config.OUTPUT_DIR / "dataset_statistics.json").write_text(json.dumps(stats, indent=2))
    return train, val, test, en_vocab, ur_vocab, stats


def load_split(name):
    path = _split_dir() / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python train.py first.")
    return pd.read_csv(path, dtype=str, keep_default_na=False)
