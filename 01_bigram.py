text = '''
the king loved the queen and the queen loved the king
the king loved playing cricket in the garden
the queen loved playing chess in the palace
the king and the queen walk in the garden
the king loved the kingdom and the people loved the king 
'''

print(text)

words = text.lower().split()
print(words)
print()
print(len(words))
print()
print(f"First 10 words: {words[:10]}")

# pair_counts = {"the":{"king":2, "queen":1}, "king":{"loved":1}, "loved":{"the":1}}
pair_counts = {}

# input----> 'the', 'king' , 'loved' , 'the' , 'queen'
for i in range(len(words) - 1):
    current_word = words[i]  #the
    next_word = words[i + 1]  #king

    # the : {king: 3, loved: 4, queen: 3, playing: 2, kingdom: 1, people: 1}
    # if we have  not seen the current word before, we need to add it to the dictionary now create a empty dict
    if current_word not in pair_counts:
        pair_counts[current_word] = {}

    # if we have not seen the next word ----> 
    if next_word not in pair_counts[current_word]:
        pair_counts[current_word][next_word] = 0

    # increment the count of the next word for the current word
    pair_counts[current_word][next_word] += 1

print("After 'the' :" , pair_counts['the'])
print("After 'king' :" , pair_counts['king'])
print("After 'loved' :" , pair_counts['loved'])   

pair_probs = {}
# pair_count--->{'the': {'king': 0.3, 'queen': 0.3, 'loved': 0.4, 'playing': 0.2, 'kingdom': 0.1, 'people': 0.1}}
# pair_probs = {the: {king: 0.3, queen: 0.3, loved: 0.4, playing: 0.2, kingdom: 0.1, people: 0.1}}
for current_word in pair_counts:
    pair_probs[current_word] = {}
    total_count = sum(pair_counts[current_word].values()) #15

    for next_word in pair_counts[current_word]: #king , queen, loved, playing, kingdom, people
        pair_probs[current_word][next_word] = pair_counts[current_word][next_word] / total_count

# print("\nProbabilities after 'the' :" )
# for word, prob in sorted(pair_probs['the'].items(), key=lambda x: -x[1],):
#     print(f"{word}: {prob:.2%}")


# Probabilities after 'the' :
# {the: {king: 40.00%
# queen: 26.67%
# garden: 13.33%
# palace: 6.67%
# kingdom: 6.67%
# people: 6.67%}}

# print()
# print(pair_probs)

import random

def generate_text(start_word, num_words=20):
    current_word = start_word
    output = [current_word]

    for _ in range(num_words):
        # DEAD end ---> thus we need to check if the current word has any next words in the pair_probs dictionary 
        if current_word not in pair_probs:
            break

        options = list(pair_probs[current_word].keys())
        probabilities = list(pair_probs[current_word].values())

        # Sample the responce based on the disribution of the next words
        next_word = random.choices(options, weights=probabilities)[0]
        output.append(next_word)
        current_word = next_word

    return " ".join(output)

print("\nGenerated text by bigram model:")
for i in range(5):
    print(f"{i+1}: {generate_text('the', 5)}") 
