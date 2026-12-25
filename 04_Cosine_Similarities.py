"""Dot product, vector magnitude and cosine similarity from scratch.

Cosine similarity measures the angle between two vectors, ignoring their
length. It is used to compare word embeddings and pick the closest words.

Run: python 04_Cosine_Similarities.py
"""

import math


def dot_product(vector_a, vector_b):
    total = 0
    for a, b in zip(vector_a, vector_b):
        total += a * b
    return total


def vec_size(vector):
    total = 0
    for value in vector:
        total += value**2
    return math.sqrt(total)


def cosine_similarity(vector_a, vector_b):
    dot = dot_product(vector_a, vector_b)
    size_a = vec_size(vector_a)
    size_b = vec_size(vector_b)
    if size_a == 0 or size_b == 0:
        return 0.0
    return dot / (size_a * size_b)


def find_best_word_in_llm(requirement, vocabulary):
    """Rank vocabulary words by cosine similarity to the requirement vector."""
    scores = {
        word: cosine_similarity(requirement, vector)
        for word, vector in vocabulary.items()
    }
    return sorted(scores.items(), key=lambda item: -item[1])


def main():
    virat = [9, 3, 7, 8]
    bumrah = [2, 10, 6, 9]
    rohit = [8, 2, 6, 7]

    print(dot_product(virat, bumrah))
    print(dot_product(virat, rohit))
    print()

    rajat = [9, 8, 7, 9]
    rahul = [90, 80, 70, 90]
    print(f"Dot Product of Rajat and Rahul: {dot_product(rajat, rahul)}")
    print(f"Dot Product of Rajat and Rajat: {dot_product(rajat, rajat)}")
    print()

    print(f"Size of the vec [3, 4] is: {vec_size([3, 4])}")
    print(f"Size of the vec [9, 8, 7, 9] is: {vec_size(rajat)}")
    print(f"Size of the vec [90, 80, 70, 90] is: {vec_size(rahul)}")
    print()

    print(f"Cosine Similarity of Rajat and Rahul: {cosine_similarity(rajat, rahul)}")
    print(f"Cosine Similarity of Rajat and Rajat: {cosine_similarity(rajat, rajat)}")
    print()

    king = [0.8, 0.6, -0.3, 0.9, 0.2]
    queen = [0.7, 0.7, -0.2, 0.8, 0.3]
    cricket = [-0.1, 0.2, 0.8, -0.4, 0.7]
    potato = [-0.2, -0.3, 0.1, -0.6, -0.2]

    print(f"Cosine Similarity of King and Queen: {cosine_similarity(king, queen)}")
    print(f"Cosine Similarity of King and Cricket: {cosine_similarity(king, cricket)}")
    print(f"Cosine Similarity of King and Potato: {cosine_similarity(king, potato)}")
    print()

    vocab = {"king": king, "queen": queen, "cricket": cricket, "potato": potato}
    requirement = [0.75, 0.65, -0.25, 0.85, 0.35]
    for word, score in find_best_word_in_llm(requirement, vocab):
        print(f" {word}: {score:.3f}")

    # Self-checks for the similarity edge cases.
    assert cosine_similarity([1, 0], [1, 0]) == 1.0
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert cosine_similarity([0, 0], [1, 2]) == 0.0
    assert vec_size([3, 4]) == 5.0


if __name__ == "__main__":
    main()
