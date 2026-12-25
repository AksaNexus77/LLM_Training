"""Word2Vec skip-gram with negative sampling from scratch in NumPy.

Each word gets two embeddings: a center vector (used when the word is the
target) and a context vector (used when the word is predicted from context).
Training pushes nearby words together and pushes random negative words apart.

Run: python 06_Words2Vec.py
"""

import math
import random

import numpy as np

SEED = 42
WINDOW_SIZE = 2
EMBEDDING_DIM = 30
LEARNING_RATE = 0.01
NUM_EPOCHS = 80
NUM_NEGATIVE = 5
CLIP_VALUE = 5.0

CORPUS = """
the king sat on the throne in the grand palace
the queen sat on the throne beside the king
the king wore a golden crown on his head
the queen wore a silver crown on her head
the king ruled the kingdom with great wisdom
the queen ruled the kingdom with great grace
the king loved playing cricket in the garden
the queen loved playing chess in the palace
the prince trained with the knight every morning
the princess studied with the sage every evening
the knight protected the king and the queen
the sage advised the king and the queen wisely
the kingdom had a beautiful garden and a grand palace
the people loved the king and the queen dearly
the crown was the symbol of the great kingdom
the king walked through the garden every evening
the queen walked through the palace every morning
the knight and the sage served the kingdom faithfully
the prince loved playing cricket with the knight
the princess loved playing chess with the sage
"""


def sigmoid(value):
    value = max(-10.0, min(10.0, float(value)))
    return 1.0 / (1.0 + math.exp(-value))


def cosine_similarity(vector_a, vector_b):
    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vector_a, vector_b) / (norm_a * norm_b))


def create_training_pairs(sentences, word_to_index, window_size):
    """Collect (center, neighbor) word-index pairs from each sentence."""
    training_pairs = []
    for sentence in sentences:
        ids = [word_to_index[word] for word in sentence]
        for center_pos, center_idx in enumerate(ids):
            window_start = max(0, center_pos - window_size)
            window_end = min(len(ids), center_pos + window_size + 1)
            for neighbor_pos in range(window_start, window_end):
                if neighbor_pos != center_pos:
                    training_pairs.append((center_idx, ids[neighbor_pos]))
    return training_pairs


def train_skipgram(training_pairs, vocab_size, word_counts, seed):
    """Train center/context embeddings with skip-gram negative sampling."""
    rng = np.random.default_rng(seed)
    center_vectors = rng.normal(0, 0.1, (vocab_size, EMBEDDING_DIM))
    context_vectors = np.zeros((vocab_size, EMBEDDING_DIM))

    # Sample negative words according to their corpus frequency^0.75.
    noise_distribution = word_counts.astype(np.float64) ** 0.75
    noise_distribution /= noise_distribution.sum()
    shuffle_rng = random.Random(seed)

    for epoch in range(NUM_EPOCHS):
        total_loss = 0.0
        shuffle_rng.shuffle(training_pairs)

        for center_idx, neighbor_idx in training_pairs:
            center_vec = center_vectors[center_idx].copy()

            # Positive pair: the neighbor really appears in the window.
            positive_vec = context_vectors[neighbor_idx].copy()
            positive_prob = sigmoid(np.dot(center_vec, positive_vec))
            positive_error = positive_prob - 1.0
            total_loss += -math.log(positive_prob + 1e-10)
            grad_center = positive_error * positive_vec
            context_vectors[neighbor_idx] -= LEARNING_RATE * positive_error * center_vec
            context_vectors[neighbor_idx] = np.clip(
                context_vectors[neighbor_idx], -CLIP_VALUE, CLIP_VALUE
            )

            # Negative pairs: random words that did not appear in the window.
            for _ in range(NUM_NEGATIVE):
                negative_idx = int(rng.choice(vocab_size, p=noise_distribution))
                while negative_idx == neighbor_idx or negative_idx == center_idx:
                    negative_idx = int(rng.choice(vocab_size, p=noise_distribution))
                negative_vec = context_vectors[negative_idx].copy()
                negative_prob = sigmoid(np.dot(center_vec, negative_vec))
                total_loss += -math.log(1.0 - negative_prob + 1e-10)
                grad_center += negative_prob * negative_vec
                context_vectors[negative_idx] -= (
                    LEARNING_RATE * negative_prob * center_vec
                )
                context_vectors[negative_idx] = np.clip(
                    context_vectors[negative_idx], -CLIP_VALUE, CLIP_VALUE
                )

            center_vectors[center_idx] -= LEARNING_RATE * grad_center
            center_vectors[center_idx] = np.clip(
                center_vectors[center_idx], -CLIP_VALUE, CLIP_VALUE
            )

        if (epoch + 1) % 10 == 0:
            average_loss = total_loss / (len(training_pairs) * (1 + NUM_NEGATIVE))
            print(f"  Epoch {epoch + 1}/{NUM_EPOCHS} - Avg Loss: {average_loss:.4f}")

    return center_vectors


def find_most_similar(word, embeddings, word_to_index, vocab, top_n=5):
    target_vec = embeddings[word_to_index[word]]
    similarities = {
        other_word: cosine_similarity(target_vec, embeddings[word_to_index[other_word]])
        for other_word in vocab
        if other_word != word
    }
    ranked = sorted(similarities.items(), key=lambda item: -item[1])
    return ranked[:top_n]


def compare_with_pretrained():
    """Compare against pretrained GloVe vectors using gensim (needs cache/internet)."""
    try:
        import gensim.downloader as api

        print("\nLoading the pre-trained model (glove-wiki-gigaword-50)...")
        pretrained = api.load("glove-wiki-gigaword-50")
    except Exception as exc:  # Network or cache errors should not hide our results.
        print(f"Skipping pre-trained comparison: {exc}")
        return

    real_pairs = [
        ("king", "queen"),
        ("king", "throne"),
        ("man", "woman"),
        ("king", "potato"),
        ("doctor", "nurse"),
        ("cat", "dog"),
    ]
    for word_a, word_b in real_pairs:
        try:
            similarity = pretrained.similarity(word_a, word_b)
            print(f"{word_a:10s} <---> {word_b:10s} {similarity:+.3f}")
        except KeyError:
            print(f"{word_a:10s} <---> {word_b:10s} (Word not in vocabulary)")


def main():
    sentences = [
        line.lower().split() for line in CORPUS.strip().splitlines() if line.strip()
    ]
    words = [word for sentence in sentences for word in sentence]

    vocab = sorted(set(words))
    vocab_size = len(vocab)
    print(f"Vocabulary size: {vocab_size}")
    print()

    word_to_index = {word: index for index, word in enumerate(vocab)}
    index_to_word = {index: word for index, word in enumerate(vocab)}
    for index, word in enumerate(vocab):
        print(f" {index:3d}: {word}")
    print()
    print(word_to_index["sat"])
    print()
    print(index_to_word[38])
    print()

    training_pairs = create_training_pairs(sentences, word_to_index, WINDOW_SIZE)
    print(f"Training pairs (window={WINDOW_SIZE}): {len(training_pairs)}")

    word_counts = np.bincount(
        [word_to_index[word] for word in words], minlength=vocab_size
    )
    print("=" * 60)
    print("TRAINING STARTED")
    print("=" * 60)
    embeddings = train_skipgram(training_pairs, vocab_size, word_counts, SEED)
    print("\nTRAINING COMPLETED")
    print("=" * 60)
    print("Similarity tests After Training")
    print("=" * 60)

    def word_similarity(word_a, word_b):
        return cosine_similarity(
            embeddings[word_to_index[word_a]], embeddings[word_to_index[word_b]]
        )

    similarity_checks = [
        ("king", "queen"),
        ("king", "throne"),
        ("king", "cricket"),
        ("garden", "palace"),
    ]
    for word_a, word_b in similarity_checks:
        similarity = word_similarity(word_a, word_b)
        bar = "#" * int(max(0.0, similarity) * 20)
        print(f"  {word_a} <-> {word_b}: {similarity:+.3f}  {bar}")

    for target_word in ["king", "queen", "garden", "chess"]:
        print(f"\nMost Similar word to {target_word}:")
        for word, similarity in find_most_similar(
            target_word, embeddings, word_to_index, vocab, top_n=5
        ):
            print(f"{word:12s} {similarity:+.3f}")

    # Self-checks for cosine similarity edge cases.
    assert abs(cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) - 1.0) < 1e-9
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0
    assert cosine_similarity(np.array([0.0, 0.0]), np.array([1.0, 2.0])) == 0.0

    compare_with_pretrained()


if __name__ == "__main__":
    main()
