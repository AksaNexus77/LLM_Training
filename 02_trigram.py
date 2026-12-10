text = """
the king loved the queen
the queen loved the king
the king loved the garden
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