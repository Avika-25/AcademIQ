import nltk
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag

text = "The capital of France is Paris."
words = word_tokenize(text)
tagged = pos_tag(words)
print(tagged)