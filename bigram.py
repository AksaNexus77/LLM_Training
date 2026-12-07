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
print(f"First 10 words: {words[:10]}")