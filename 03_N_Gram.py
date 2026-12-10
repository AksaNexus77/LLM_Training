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

    # print(counts)
# print(build_bigram_model(words, n=4))

    probs = {}
    for context in counts:
        total_count = sum(counts[context].values())
        probs[context] = {}
        for target in counts[context]:
            probs[context][target] = counts[context][target] / total_count
    return probs

bigram_probs = build_bigram_model(words, n=2)
trigram_probs = build_bigram_model(words, n=3)
quadrigram_probs = build_bigram_model(words, n=4)
ngram_probs = build_bigram_model(words, n=5)

print("Bigram - After -loved:")
for w, p in sorted(bigram_probs[('loved',)].items(), key=lambda x: -x[1])[:5]:
    print(f"{w}: {p:.2%}")

print("\nTrigram - After -loved the:")
for w, p in sorted(trigram_probs[('loved', 'the')].items(), key=lambda x: -x[1])[:5]:
    print(f"{w}: {p:.2%}")

print("\nQuadrigram - After -loved the king:")
for w, p in sorted(quadrigram_probs[('loved', 'the', 'king')].items(), key=lambda x: -x[1])[:5]:
    print(f"{w}: {p:.2%}") 

import random
def generate_ngram(model, n , start_words, num_words=10):
    output = list(start_words)  # Get the last (n-1) words as context
    for _ in range(num_words):
        context = tuple(output[-(n-1):])  # Get the last (n-1) words as context
        if context not in model:
            break  # Stop if the context is not in the model
        options = list(model[context].keys())
        probs = list(model[context].values())

        next_word = random.choices(options, weights=probs ,k=1)[0]
        output.append(next_word)
    return " ".join(output)

print("\nBigram - output:")
for i in range(3):
    print(f"{generate_ngram(bigram_probs, 2, ('the',), )}")

print("\nTrigram - output:")
for i in range(3):
    print(f"{generate_ngram(trigram_probs, 3, ('the', 'king'), )}")

print("\nQuadrigram - output:")
for i in range(3):  
    print(f"{generate_ngram(quadrigram_probs, 4, ('the', 'king', 'loved'), )}") 

