import nltk
import spacy
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
import string

# Download required NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Input sentences
sentences = [
    "The cat is sleeping on the mat.",
    "Dogs are running quickly in the park.",
    "He enjoys reading books every evening."
]

# Initialize tools
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()
nlp = spacy.load("en_core_web_sm")

print("=== NLTK Preprocessing ===")
for sent in sentences:
    # Tokenization
    tokens = nltk.word_tokenize(sent)
    # Lowercasing
    tokens = [t.lower() for t in tokens]
    # Remove stopwords and punctuation
    tokens = [t for t in tokens if t not in stop_words and t not in string.punctuation]
    # Stemming
    stems = [stemmer.stem(t) for t in tokens]
    # Lemmatization
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    print(f"Original: {sent}")
    print(f"Tokens: {tokens}")
    print(f"Stems: {stems}")
    print(f"Lemmas: {lemmas}")
    print()

print("=== spaCy Preprocessing ===")
for sent in sentences:
    doc = nlp(sent.lower())
    tokens = [token.text for token in doc if token.text not in stop_words and token.text not in string.punctuation]
    lemmas = [token.lemma_ for token in doc if token.text not in stop_words and token.text not in string.punctuation]
    print(f"Original: {sent}")
    print(f"Tokens: {tokens}")
    print(f"Lemmas: {lemmas}")
    print()

from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

# Gold data
gold = [
    ["cat", "sleep", "mat"],
    ["dog", "run", "quickly", "park"],
    ["enjoy", "read", "book", "evening"]
]

# Example: Collect spaCy results
spacy_results = []
for sent in sentences:
    doc = nlp(sent.lower())
    lemmas = [token.lemma_ for token in doc if token.text not in stop_words and token.text not in string.punctuation]
    spacy_results.append(lemmas)

# Flatten lists for evaluation
gold_flat = [w for s in gold for w in s]
spacy_flat = [w for s in spacy_results for w in s]

# Align lengths (for demonstration, truncate/pad)
min_len = min(len(gold_flat), len(spacy_flat))
gold_flat = gold_flat[:min_len]
spacy_flat = spacy_flat[:min_len]

# Binary evaluation: exact match
y_true = [1]*len(gold_flat)  # gold words
y_pred = [1 if g==p else 0 for g,p in zip(gold_flat, spacy_flat)]

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1-score:", f1_score(y_true, y_pred))