"""N-gram language models from scratch.

Build bigram, trigram, 4-gram and 5-gram probability tables from the same
corpus, inspect next-word distributions, and generate sample text from each.

Run: python 03_N_Gram.py
"""

import random

SEED = 42

TEXT = """
the king loved playing cricket in the royal garden every evening
the queen loved playing chess in the grand palace every afternoon
the king and the queen walked in the royal garden together
the people loved the king because the king loved the people
the king loved the queen and the queen loved the king dearly
the royal garden was beautiful in the evening light
the grand palace had a chess room where the queen played every day
"""


def build_ngram_probs(sentences, n=2):
    """Map each (n-1)-word context to next-word probabilities.

    Each sentence is processed separately so n-grams never cross sentence
    boundaries.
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


def generate_ngram(model, n, start_words, num_words=10, rng=None):
    """Generate words conditioned on the last n-1 words."""
    rng = rng or random.Random(SEED)
    output = list(start_words)
    for _ in range(num_words):
        context = tuple(output[-(n - 1) :])
        options = model.get(context)
        if not options:
            break  # Stop if the context is not in the model.
        next_word = rng.choices(list(options), weights=list(options.values()))[0]
        output.append(next_word)
    return " ".join(output)


def print_top(probs, context, title):
    print(f"\n{title} {context}:")
    for word, prob in sorted(probs[context].items(), key=lambda item: -item[1])[:5]:
        print(f"{word}: {prob:.2%}")


def main():
    sentences = [
        line.lower().split() for line in TEXT.strip().splitlines() if line.strip()
    ]

    models = {n: build_ngram_probs(sentences, n) for n in (2, 3, 4, 5)}
    for model in models.values():
        for distribution in model.values():
            assert abs(sum(distribution.values()) - 1.0) < 1e-9

    print_top(models[2], ("loved",), "Bigram - after")
    print_top(models[3], ("loved", "the"), "Trigram - after")
    print_top(models[4], ("king", "loved", "the"), "4-gram - after")
    print_top(models[5], ("in", "the", "royal", "garden"), "5-gram - after")

    rng = random.Random(SEED)
    samples = [
        (2, ("the",), "Bigram"),
        (3, ("the", "king"), "Trigram"),
        (4, ("the", "king", "loved"), "4-gram"),
        (5, ("in", "the", "royal", "garden"), "5-gram"),
    ]
    for n, start_words, label in samples:
        print(f"\n{label} - output:")
        for _ in range(3):
            print(generate_ngram(models[n], n, start_words, 10, rng))


if __name__ == "__main__":
    main()
