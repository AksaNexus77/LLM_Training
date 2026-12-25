"""Bigram language model from scratch.

Count every pair of consecutive words, turn the counts into next-word
probabilities, then sample a sentence one word at a time.

Run: python 01_bigram.py
"""

import random

SEED = 42

TEXT = """
the king loved the queen and the queen loved the king
the king loved playing cricket in the garden
the queen loved playing chess in the palace
the king and the queen walk in the garden
the king loved the kingdom and the people loved the king
"""


def build_pair_counts(sentences):
    """Count how often each word is followed by every other word."""
    pair_counts = {}
    for words in sentences:
        for current_word, next_word in zip(words, words[1:]):
            pair_counts.setdefault(current_word, {})
            pair_counts[current_word][next_word] = (
                pair_counts[current_word].get(next_word, 0) + 1
            )
    return pair_counts


def counts_to_probabilities(pair_counts):
    """Turn raw counts into probability distributions per current word."""
    pair_probs = {}
    for current_word, next_counts in pair_counts.items():
        total_count = sum(next_counts.values())
        pair_probs[current_word] = {
            next_word: count / total_count for next_word, count in next_counts.items()
        }
    return pair_probs


def generate_text(pair_probs, start_word, num_words=20, rng=None):
    """Sample the next word according to pair probabilities."""
    rng = rng or random.Random(SEED)
    current_word = start_word.lower()
    output = [current_word]

    for _ in range(num_words):
        # A dead end occurs when the current word never appears before another word.
        options = pair_probs.get(current_word)
        if not options:
            break

        next_word = rng.choices(list(options), weights=list(options.values()))[0]
        output.append(next_word)
        current_word = next_word

    return " ".join(output)


def main():
    print(TEXT)

    sentences = [
        line.lower().split() for line in TEXT.strip().splitlines() if line.strip()
    ]
    words = [word for sentence in sentences for word in sentence]
    print(words)
    print()
    print(len(words))
    print()
    print(f"First 10 words: {words[:10]}")

    pair_counts = build_pair_counts(sentences)
    print("After 'the' :", pair_counts["the"])
    print("After 'king' :", pair_counts["king"])
    print("After 'loved' :", pair_counts["loved"])

    pair_probs = counts_to_probabilities(pair_counts)
    # Self-check: every probability distribution must sum to 1.
    for current_word, distribution in pair_probs.items():
        assert abs(sum(distribution.values()) - 1.0) < 1e-9, current_word

    rng = random.Random(SEED)
    print("\nGenerated text by bigram model:")
    for i in range(5):
        print(f"{i + 1}: {generate_text(pair_probs, 'the', 5, rng)}")


if __name__ == "__main__":
    main()
