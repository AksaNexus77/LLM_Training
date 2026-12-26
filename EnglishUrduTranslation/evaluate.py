"""Evaluate the best checkpoint on the held-out test split."""
import argparse
import json

import pandas as pd
import sacrebleu

from translation import config
from translation.data import load_split, make_arrays
from translation.inference import Translator, detokenize
from translation.training import make_steps, run_epoch


def corpus_bleu(predictions, references):
    # Text is already tokenized by our cleaning step, so use tokenize="none".
    return sacrebleu.corpus_bleu(predictions, [references], tokenize="none").score


def observe(frame, en_vocab, column):
    """Simple measurable signs of translation quality."""
    preds = frame[column].str.split()
    return {
        "exact_match_rate": float((frame[column] == frame["reference"]).mean()),
        "length_ratio_prediction_to_reference":
            float(preds.str.len().sum() / frame["reference"].str.split().str.len().sum()),
        "outputs_with_back_to_back_repeats":
            float(preds.map(lambda w: any(a == b for a, b in zip(w, w[1:]))).mean()),
        "sources_with_unknown_words":
            float(frame["english"].map(lambda s: any(w not in en_vocab.word2idx for w in s.split())).mean()),
    }


def evaluate(limit=None, beam_width=config.BEAM_WIDTH):
    translator = Translator()
    test = load_split("test")
    _, eval_step = make_steps(translator.model)
    loss, accuracy = run_epoch(eval_step, make_arrays(test, translator.en_vocab, translator.ur_vocab),
                               config.BATCH_SIZE)

    subset = test.head(limit) if limit else test
    result = pd.DataFrame({"english": subset["english"], "reference": subset["urdu"]})
    result["greedy"] = [" ".join(translator.greedy(s)[0]) for s in subset["english"]]
    result["beam"] = [" ".join(translator.beam(s, beam_width)) for s in subset["english"]]

    report = {"test_pairs": len(test), "test_loss": float(loss), "token_accuracy": float(accuracy),
              "pairs_used_for_bleu": len(subset), "beam_width": beam_width}
    for method in ("greedy", "beam"):
        report[method] = {"corpus_bleu": corpus_bleu(list(result[method]), list(result["reference"])),
                          **observe(result, translator.en_vocab, method)}

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (config.OUTPUT_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2))
    result.to_csv(config.OUTPUT_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")
    lines = ["# Sample translations", "",
             "BLEU and token accuracy measure overlap with one reference. They do not prove "
             "that a translation is correct, so read the samples too.", ""]
    for row in result.head(15).itertuples():
        lines += [f"**English:** {row.english}", "",
                  f"- Reference: {detokenize(row.reference)}",
                  f"- Greedy: {detokenize(row.greedy)}",
                  f"- Beam: {detokenize(row.beam)}", ""]
    (config.OUTPUT_DIR / "sample_translations.md").write_text("\n".join(lines), encoding="utf-8")
    return report, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate on the test split")
    parser.add_argument("--limit", type=int, help="translate only the first N test pairs")
    parser.add_argument("--beam-width", type=int, default=config.BEAM_WIDTH)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.limit, args.beam_width)[0], indent=2))
