"""Matrix multiplication for LLM embedding similarity search.

A score vector for every token in a vocabulary is one matrix-vector product:
`vocabulary @ requirement`. Doing it with Python loops is much slower.

Run: python 05_matrix_multiplication.py
"""

import time

import numpy as np

SEED = 42
VOCAB_SIZE = 50_000
DIMENSION = 512
LOOP_ROWS = 2_000


def main():
    cricketer = np.array(
        [
            [9, 7, 3, 8],  # virat
            [2, 10, 6, 9],  # bumrah
            [8, 2, 6, 7],  # rohit
        ]
    )
    print(cricketer)
    print()

    ideal_captain = np.array([8, 5, 7, 9])
    names = ["virat", "bumrah", "rohit"]

    print("One at a time (loop):")
    loop_scores = []
    for i, name in enumerate(names):
        score = 0
        for j in range(4):
            score += int(cricketer[i][j]) * int(ideal_captain[j])
        loop_scores.append(score)
        print(f"{name}: {score}")

    print("\nAll at once (matrix multiplication):")
    all_scores = cricketer @ ideal_captain
    for name, score in zip(names, all_scores):
        print(f"{name}: {score}")
    assert np.array_equal(loop_scores, all_scores)

    # Smaller than a real LLM embedding table (~1.6 GB at 100k x 4096) so the
    # benchmark runs comfortably on CPU.
    rng = np.random.default_rng(SEED)
    vocabulary = rng.random((VOCAB_SIZE, DIMENSION), dtype=np.float32)
    requirement = rng.random(DIMENSION, dtype=np.float32)

    print(f"\nVocabulary matrix: {vocabulary.shape} ({vocabulary.dtype})")
    print(f"Requirement vector: {requirement.shape}")
    print()

    start_time = time.perf_counter()
    loop_scores = np.array(
        [
            sum(float(a) * float(b) for a, b in zip(vocabulary[i], requirement))
            for i in range(LOOP_ROWS)
        ]
    )
    loop_time = time.perf_counter() - start_time

    start_time = time.perf_counter()
    scores_fast = vocabulary @ requirement
    matrix_time = time.perf_counter() - start_time

    assert np.allclose(loop_scores, scores_fast[:LOOP_ROWS], rtol=1e-4, atol=1e-3)
    print(f"Python loop ({LOOP_ROWS:,} rows): {loop_time:.4f}s")
    print(f"Matrix multiplication (all {VOCAB_SIZE:,} rows): {matrix_time:.4f}s")
    print(f"Best matching token index: {int(scores_fast.argmax())}")


if __name__ == "__main__":
    main()
