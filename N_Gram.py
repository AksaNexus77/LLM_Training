text = """
the king loved playing cricket in the royal garden every evening
the queen loved playing chess in the grand palace every afternoon
the king and the queen walked in the royal garden together
the people loved the king because the king loved the people
the king loved the queen and the queen loved the king dearly
the royal garden was beautiful in the evening light
the grand palace had a chess room where the queen played every day
"""

# print(text) 
words = text.lower().split()
# print(words)

def build_bigram_model(words , n=2):
    counts = {}
    for i in range(len(words) - n + 1): 
        context = tuple(words[i:i+n-1])  # current context (n-1 words)
        target = words[i+n-1]  # next word (target)

        if context not in counts:
            counts[context] = {}

        if target not in counts[context]:
            counts[context][target] = 0

        counts[context][target] += 1

    print(counts)

print(build_bigram_model(words, n=2))

