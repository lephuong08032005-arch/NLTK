import nltk
import re
import string  
# Download required NLTK resources (run once)
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

#input text 
text = "Le Nguyen Truc Phuong. I’m 20 years old. My email bonglualeo@gmail.com. I am studying at HUFLIT. Watching comedy films is my cup of tea. I like green and blue. My phone number is 8855774746." 

print("Original Text:")
print(text) 

#tokenization
tokens = word_tokenize(text)
print("\nTokens:")
print(tokens)   

#lowercasing
lower_tokens = [token.lower() for token in tokens]
print("\nLowercased Tokens:")
print(lower_tokens) 

#Stopword Removal
stop_words = set(stopwords.words('english'))
filtered_tokens = [token for token in lower_tokens if token not in stop_words]
print("\nFiltered Tokens (Stopwords Removed):")
print(filtered_tokens)

#punctuation Removal
punctuation_removed_tokens = [token for token in filtered_tokens if token not in string.punctuation]
print("\nPunctuation Removed Tokens:")
print(punctuation_removed_tokens)

#Stemming
stemmer = PorterStemmer()
stemmed_tokens = [stemmer.stem(token) for token in punctuation_removed_tokens]
print("\nStemmed Tokens:")
print(stemmed_tokens)

#Lemmatization
lemmatizer = WordNetLemmatizer()
lemmatized_tokens = [lemmatizer.lemmatize(token) for token in punctuation_removed_tokens]
print("\nLemmatized Tokens:")
print(lemmatized_tokens)

#Text Normalization Function
def normalize_text(input_text):
    # Tokenization
    tokens = word_tokenize(input_text)
    # Lowercasing
    lower_tokens = [token.lower() for token in tokens]
    # Stopword Removal
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [token for token in lower_tokens if token not in stop_words]
    # Punctuation Removal
    punctuation_removed_tokens = [token for token in filtered_tokens if token not in string.punctuation]
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in punctuation_removed_tokens]
    return lemmatized_tokens
