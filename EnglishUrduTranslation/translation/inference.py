"""Greedy and beam search decoding."""
import json
import re
from functools import lru_cache

import numpy as np
import tensorflow as tf

from . import config
from .data import EOS_ID, PAD_ID, SOS_ID, UNK_ID, Vocabulary, normalize_english
from .model import build_model


def detokenize(text):
    """Remove the space that tokenization put before punctuation."""
    return re.sub(r"\s+([\u06d4\u061f\u060c\u061b.,?!])", r"\1", text)


class Translator:
    def __init__(self):
        folder = config.CHECKPOINT_DIR
        needed = [config.WEIGHTS_FILE, config.MODEL_CONFIG_FILE,
                  config.EN_VOCAB_FILE, config.UR_VOCAB_FILE]
        missing = [n for n in needed if not (folder / n).exists()]
        if missing:
            raise FileNotFoundError(f"Missing in {folder}: {', '.join(missing)}. Run python train.py first.")
        self.en_vocab = Vocabulary.load(folder / config.EN_VOCAB_FILE)
        self.ur_vocab = Vocabulary.load(folder / config.UR_VOCAB_FILE)
        self.model = build_model(json.loads((folder / config.MODEL_CONFIG_FILE).read_text()))
        self.model.load_weights(folder / config.WEIGHTS_FILE)

    def _encode(self, sentence):
        words = normalize_english(sentence).split()[: config.MAX_LEN]
        if not words:
            raise ValueError("Please enter an English sentence.")
        ids = self.en_vocab.encode(" ".join(words)) + [EOS_ID]
        return words, self.model.encoder(tf.constant([ids], tf.int32))

    def _step(self, token, h, c, enc_out, mask):
        """Predict the next word. Returns log-probabilities and the new state."""
        logits, h, c, weights = self.model.decoder(
            tf.constant([[token]], tf.int32), h, c, enc_out, mask)
        log_probs = tf.nn.log_softmax(logits[0, 0]).numpy()
        log_probs[[PAD_ID, SOS_ID, UNK_ID]] = -np.inf     # never output these
        return log_probs, h, c, weights[0, 0].numpy()

    def greedy(self, sentence):
        """Returns (urdu_tokens, attention_matrix, english_tokens)."""
        words, (enc_out, h, c, mask) = self._encode(sentence)
        token, output, attention = SOS_ID, [], []
        for _ in range(config.MAX_LEN):
            log_probs, h, c, weights = self._step(token, h, c, enc_out, mask)
            token = int(np.argmax(log_probs))
            if token == EOS_ID:
                break
            output.append(token)
            attention.append(weights)
        return ([self.ur_vocab.idx2word[i] for i in output],
                np.array(attention), words + ["<EOS>"])

    def beam(self, sentence, width=config.BEAM_WIDTH):
        """Keep the `width` best partial sentences at every step."""
        if width < 1:
            raise ValueError("Beam width must be at least 1.")
        _, (enc_out, h, c, mask) = self._encode(sentence)
        beams = [(0.0, [SOS_ID], h, c)]        # (total log-prob, ids, state h, state c)
        finished = []

        def normalised(item):
            # Without this, short sentences always win (fewer negative terms).
            return item[0] / ((len(item[1]) - 1) ** config.LENGTH_PENALTY)

        for _ in range(config.MAX_LEN):
            candidates = []
            for score, ids, h_, c_ in beams:
                log_probs, new_h, new_c, _ = self._step(ids[-1], h_, c_, enc_out, mask)
                for token in np.argsort(log_probs)[-width:]:
                    if np.isfinite(log_probs[token]):
                        candidates.append((score + float(log_probs[token]),
                                           ids + [int(token)], new_h, new_c))
            beams = []
            for item in sorted(candidates, key=lambda x: x[0], reverse=True)[:width]:
                (finished if item[1][-1] == EOS_ID else beams).append(item)
            if not beams or len(finished) >= width:
                break
        best = max(finished or beams, key=normalised)
        return self.ur_vocab.decode(best[1]).split()

    def translate(self, sentence, method="greedy", beam_width=config.BEAM_WIDTH):
        if method == "greedy":
            tokens = self.greedy(sentence)[0]
        elif method == "beam":
            tokens = self.beam(sentence, beam_width)
        else:
            raise ValueError("method must be 'greedy' or 'beam'")
        return detokenize(" ".join(tokens))


@lru_cache(maxsize=1)
def get_translator():
    return Translator()


def translate_english_to_urdu(sentence, method="greedy", beam_width=config.BEAM_WIDTH):
    return get_translator().translate(sentence, method, beam_width)
