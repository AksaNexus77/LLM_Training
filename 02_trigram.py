"""Bigram and trigram language models from scratch.

A trigram model looks at the previous two words to predict the next word.
This script builds both bigram and trigram probability tables from a tiny
corpus, prints example distributions, and samples text from each model.

Run: python 02_trigram.py
"""

import random

SEED = 42

TEXT = """
the king loved the queen
the queen loved the king
the king loved the garden
"""


def build_ngram_probs(sentences, n=2):
    """Build next-word probabilities for an n-gram model.

    `n` counts the context words plus the target word, so n=2 is a bigram
    (1-word context) and n=3 is a trigram (2-word context). Each sentence is
    processed separately so n-grams never cross sentence boundaries.
    """
    counts = {}
    for words in sentences:
        for i in range(len(words) - n + 1):
            context = tuple(words[i : i + n - 1])
            target = words[i + n - 1]
            counts.setdefault(context, {})
            counts[context][target] = counts[context].get(target, 0) + 1

    probs = {}
    for context, targets in counts.items():
        total_count = sum(targets.values())
        probs[context] = {word: count / total_count for word, count in targets.items()}
    return probs


def generate_text(probs, n, start_words, num_words=10, rng=None):
    """Generate words using the last n-1 words as context."""
    rng = rng or random.Random(SEED)
    output = list(start_words)
    for _ in range(num_words):
        context = tuple(output[-(n - 1) :])
        options = probs.get(context)
        if not options:
            break
        next_word = rng.choices(list(options), weights=list(options.values()))[0]
        output.append(next_word)
    return " ".join(output)


def print_distribution(probs, context, title):
    print(f"\n{title}: {context}")
    distribution = probs.get(context)
    if not distribution:
        print("  (context not seen in corpus)")
        return
    for word, prob in sorted(distribution.items(), key=lambda item: -item[1]):
        print(f"  {word}: {prob:.2%} ({prob:.3f})")


def main():
    sentences = [
        line.lower().split() for line in TEXT.strip().splitlines() if line.strip()
    ]

    bigram_probs = build_ngram_probs(sentences, n=2)
    trigram_probs = build_ngram_probs(sentences, n=3)
    for model in (bigram_probs, trigram_probs):
        for distribution in model.values():
            assert abs(sum(distribution.values()) - 1.0) < 1e-9

    print_distribution(bigram_probs, ("the",), "Bigram - after 'the'")
    print_distribution(bigram_probs, ("loved",), "Bigram - after 'loved'")
    print_distribution(trigram_probs, ("the", "king"), "Trigram - after 'the king'")
    print_distribution(trigram_probs, ("the", "queen"), "Trigram - after 'the queen'")

    rng = random.Random(SEED)
    print("\nBigram - generated text:")
    for _ in range(3):
        print(" ", generate_text(bigram_probs, 2, ("the",), 8, rng))

    print("\nTrigram - generated text:")
    for _ in range(3):
        print(" ", generate_text(trigram_probs, 3, ("the", "king"), 8, rng))


if __name__ == "__main__":
    main()
