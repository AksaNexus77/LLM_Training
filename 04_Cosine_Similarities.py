virat = [9, 3, 7, 8]
bumrah = [2, 10, 6, 9]
rohit = [8, 2, 6, 7]

def dot_product(vect_a, vect_b):
    total = 0
    for i in range(len(vect_a)):
        total += vect_a[i] * vect_b[i]
    return total

print(dot_product(virat, bumrah))
print(dot_product(virat, rohit))
print()

rajat  = [9, 8, 7, 9]
rahul = [90, 80, 70, 90]

print(f"Dot Product of Rajat and Rahul: {dot_product(rajat, rahul)}")
print(f"Dot Product of Rajat and Rajat: {dot_product(rajat, rajat)}")
print()

# Cosine Similarity = (A . B) / (||A|| * ||B||)

import math
def vec_size(vect):
    total = 0
    for x in vect:
        total += x ** 2
    return math.sqrt(total)
print(f"Size of the vec [3, 4] is: {vec_size([3, 4])}")
print(f"Size of the vec [9, 8, 7, 9] is: {vec_size(rajat)}")
print(f"Size of the vec [90, 80, 70, 90] is: {vec_size(rahul)}")
print()

def cosine_similarity(vect_a, vect_b):
    dot = dot_product(vect_a, vect_b)
    size_a = vec_size(vect_a)
    size_b = vec_size(vect_b)

    if size_a == 0 or size_b == 0:
        return 0.0
    return dot / (size_a * size_b)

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

def find_best_word_in_llm(requirment, vocabulary):
    scores = {}
    for word_name, word_vector in vocabulary.items():
        scores[word_name] = cosine_similarity(requirment, word_vector)
    return sorted(scores.items(), key=lambda x: -x[1])

vocab = {"king": king, "queen": queen, "cricket": cricket, "potato": potato}
requirement = [0.75, 0.65, -0.25, 0.85, 0.35]

for word, score in find_best_word_in_llm(requirement, vocab):
    print(f" {word}: {score:.3f}") 
