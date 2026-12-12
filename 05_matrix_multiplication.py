import numpy as np

cricketer = np.array([
    [9, 7, 3, 8], #virat
    [2, 10, 6, 9], #bumrah
    [8, 2, 6, 7]   #rohid
    ])
print(cricketer)
print()

ideal_captain = np.array([8, 5, 7, 9])
names = ["virat", "bumrah", "rohit"]
print("One at a time (loop):")
for i, name in enumerate(names):
    score = 0
    for j in range(4):
        score += cricketer[i][j] * ideal_captain[j]
    print(f"{name}: {score}")
print("\nAll at once (matrix multiplication):")
all_scores = cricketer @ ideal_captain
for name, score in zip(names, all_scores):
    print(f"{name}: {score}")

import time

vocab_size = 100000
dimention = 4096

#All the word vectors are generated randomly for demonstration purposes. In a real-world scenario, these would be pre-trained embeddings.
vocabulary = np.random.rand(vocab_size, dimention).astype(np.float32)

#Requirement vector is a single vector of size dimention, which is 4096 in this case. It is generated randomly for demonstration purposes.
requirement = np.random.rand(dimention).astype(np.float32)

print(vocabulary)
print()
print(requirement)
print()
print(len(requirement))
print()

# start_time = time.time()
# scores_slow = []

# for i in range(vocab_size):
#     score = 0
#     for j in range(dimention):
#         score += vocabulary[i][j] * requirement[j]
#     scores_slow.append(score)
# loop_time = time.time() - start_time
# print(f"The loop time is: {loop_time}") #1100000 * 4096 = 4,505,600,000 multiplications time = 336.9709539413452 seconds  

start_time = time.time()
scores_fast = vocabulary @ requirement
matrix_time = time.time() - start_time
print(matrix_time) #1100000 * 4096 = 4,505,600,000 multiplications time = 0.18795371055603027 seconds
print()

