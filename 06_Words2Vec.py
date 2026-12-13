import numpy as np
import random

corpus = """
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

words = corpus.lower().split()

vocab = sorted(set(words))
vocab_size = len(vocab)
print(f"Vocabulary size: {vocab_size}")
print()

# Dictionary to map words to indices and vice versa
word_to_index = {word: index for index, word in enumerate(vocab)}
index_to_word = {index: word for index, word in enumerate(vocab)}

for i, word in enumerate(vocab):
    print(f" {i:3d}: {word}")
print()    
print(word_to_index["sat"])
print()
print(index_to_word[38])
print()

window_size = 2

def create_training_pair(words, window_size):
    training_pairs = []
    for centre_pos in range(len(words)):
        centre_idx = word_to_index[words[centre_pos]]
        window_start = max(0, centre_pos - window_size)
        window_end = min(len(words), centre_pos + window_size + 1)

        for neighbor_pos in range(window_start, window_end):
            if neighbor_pos != centre_pos:
                neighbor_idx = word_to_index[words[neighbor_pos]]
                training_pairs.append((centre_idx, neighbor_idx))
    return training_pairs

training_pairs = create_training_pair(words, window_size)
embedding_dim = 30
np.random.seed(42)
vectors = np.random.randn(vocab_size, embedding_dim) * 0.1

def cosine_similarity(vec1, vec2):
    if isinstance(vec1, str):
        v1 = vectors[word_to_index[vec1]]
    else:
        v1 = vec1

    if isinstance(vec2, str):
        v2 = vectors[word_to_index[vec2]]
    else:
        v2 = vec2

    dot = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 == 0 or norm2 == 0:
        return 0
    return dot / (norm1 * norm2)

# Stable learning rate to prevent nan errors
LEARNING_RATE = 0.01
NUM_EPOCHS = 80
NUM_NEGATIVE = 5

def sigmoid(x):
    x = np.clip(x, -10, 10)
    return 1 / (1 + np.exp(-x))

print("=" * 60)
print("TRAINING STARTED")
print("=" * 60)

for epoch in range(NUM_EPOCHS):
    total_loss = 0
    random.shuffle(training_pairs)

    for centre_idx, neighbor_idx in training_pairs:
        centre_vec = vectors[centre_idx]
        neighbor_vec = vectors[neighbor_idx]

        # Using Dot Product for training (standard for Word2Vec)
        similarity = np.dot(centre_vec, neighbor_vec)
        confidence = sigmoid(similarity)

        error = confidence - 1
        total_loss += -np.log(confidence + 1e-10)

        # Positive Update
        vectors[centre_idx] -= LEARNING_RATE * error * neighbor_vec
        vectors[neighbor_idx] -= LEARNING_RATE * error * centre_vec

        # Negative Sampling
        for _ in range(NUM_NEGATIVE):
            neg_idx = random.randint(0, vocab_size - 1)
            neg_vec = vectors[neg_idx]

            neg_similarity = np.dot(centre_vec, neg_vec)
            neg_confidence = sigmoid(neg_similarity)

            neg_error = neg_confidence
            total_loss += -np.log(1 - neg_confidence + 1e-10)
            
            # Negative Update
            vectors[centre_idx] -= LEARNING_RATE * neg_error * neg_vec
            vectors[neg_idx] -= LEARNING_RATE * neg_error * centre_vec

        # Prevent vectors from exploding (Gradient Clipping)
        vectors[centre_idx] = np.clip(vectors[centre_idx], -5, 5)
        vectors[neighbor_idx] = np.clip(vectors[neighbor_idx], -5, 5)
        if 'neg_idx' in locals():
            vectors[neg_idx] = np.clip(vectors[neg_idx], -5, 5)

    # Print progress every 10 epochs
    if (epoch + 1) % 10 == 0:
        avg_loss = total_loss / len(training_pairs)

        sim_kq = cosine_similarity('king', 'queen')
        sim_kt = cosine_similarity('king', 'throne')
        sim_kc = cosine_similarity('king', 'cricket')
        sim_gp = cosine_similarity('garden', 'palace')

        print(f"\n  Epoch {epoch+1}/{NUM_EPOCHS} - Avg Loss: {avg_loss:.4f}")
        print(f"  king <-> queen:   {sim_kq:+.3f}  {'█' * int(max(0, sim_kq) * 20)}")
        print(f"  king <-> throne:  {sim_kt:+.3f}  {'█' * int(max(0, sim_kt) * 20)}")
        print(f"  king <-> cricket: {sim_kc:+.3f}  {'█' * int(max(0, sim_kc) * 20)}")
        print(f"  garden <-> palace:{sim_gp:+.3f}  {'█' * int(max(0, sim_gp) * 20)}")

print("\nTRAINING COMPLETED")
print("=" * 60)
print("Similarity tests After Training")
print("=" * 60)


# ---------------------------------------------------------
# FINAL CODE: Find Most Similar Words
# ---------------------------------------------------------

def find_most_similar(word, top_n=5):
    word_vec = vectors[word_to_index[word]]
    
    similarities = {}
    for other_word in vocab:
        if other_word == word:
            continue
            
        other_vec = vectors[word_to_index[other_word]]
        dot = np.dot(word_vec, other_vec)
        norm1 = np.linalg.norm(word_vec)
        norm2 = np.linalg.norm(other_vec)
        
        # Safety check to avoid dividing by zero
        if norm1 == 0 or norm2 == 0:
            sim = 0
        else:
            sim = dot / (norm1 * norm2)
            
        similarities[other_word] = sim
        
    ranked = sorted(similarities.items(), key=lambda x: -x[1])
    return ranked[:top_n]

# Run the final test loop to show the most similar words
for target_word in ["king", "queen", "garden", "chess"]:
    print(f"Most Similar word to {target_word}:")
    for word, sim in find_most_similar(target_word, 5):
        print(f"{word:12s} {sim:+.3f}")
    print() # Blank line for readability

import gensim.downloader as api

print("Loading the pre-trained model")
pretrained = api.load("glove-wiki-gigaword-50")

real_pairs = [
    ("king", "queen"),
    ("king", "throne"),
    ("man", "woman"),
    ("king", "potato"),
    ("doctor", "nurse"),
    ("cat", "dog")
]

for w1, w2 in real_pairs:
    try:
        sim = pretrained.similarity(w1, w2)
        print(f"{w1:10s} <---> {w2:10s} {sim:+.3f}")
    except KeyError:
        # This handles cases where a word isn't in the dictionary
        print(f"{w1:10s} <---> {w2:10s} (Word not in vocabulary)")