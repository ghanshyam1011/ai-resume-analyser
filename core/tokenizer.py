import re
import os
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from typing import List, Set, Tuple
import spacy

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

# Initialize spaCy for better NER and lemmatization
try:
    nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
except OSError:
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])

# Initialize lemmatizer
lemmatizer = WordNetLemmatizer()

# Enhanced stopwords with NLTK's stopwords and additional technical terms
STOPWORDS = set(stopwords.words('english')) | {
    'etc', 'eg', 'ie', 'cf', 'mr', 'mrs', 'ms', 'dr', 'prof', 'inc', 'ltd',
    'llc', 'co', 'corp', 'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug',
    'sep', 'oct', 'nov', 'dec', 'mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'
}

# Enhanced token pattern to handle more cases
TOKEN_PATTERN = re.compile(
    r"(?:[A-Za-z]+\.)+[A-Za-z]+|\b\d+(?:\.\d+)?%?\b|\b(?:[A-Za-z0-9][-.#]?)+",
    re.UNICODE
)

def lemmatize_text(text: str) -> str:
    """Lemmatize text using spaCy for better accuracy."""
    doc = nlp(text.lower())
    return ' '.join([token.lemma_ for token in doc])

def tokenize(text: str) -> List[str]:
    """Tokenize text with enhanced pattern matching."""
    if not text:
        return []
    return TOKEN_PATTERN.findall(text)

def preprocess_text(text: str) -> List[str]:
    """
    Preprocess text by:
    1. Converting to lowercase
    2. Tokenizing
    3. Removing stopwords and short tokens
    4. Lemmatizing
    """
    if not text:
        return []
    
    # Basic cleaning
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Tokenize
    tokens = tokenize(text)
    
    # Process tokens
    processed_tokens = []
    for token in tokens:
        # Skip short tokens and stopwords
        if len(token) <= 1 or token.lower() in STOPWORDS:
            continue
            
        # Handle special cases like C++, .NET, etc.
        if any(c in token for c in '+.#'):
            processed_tokens.append(token.lower())
            continue
            
        # Lemmatize and add if not a stopword
        lemma = lemmatizer.lemmatize(token.lower())
        processed_tokens.append(lemma)
    
    return processed_tokens

def join_for_vectorizer(tokens: List[str]) -> str:
    """Join tokens for vectorizer input."""
    return ' '.join(tokens) if tokens else ''

def extract_skills(text: str, skills_vocab: Set[str]) -> List[str]:
    """Extract skills from text using a vocabulary of known skills."""
    if not text or not skills_vocab:
        return []
    
    # Preprocess text and find matching skills
    tokens = preprocess_text(text)
    found_skills = set()
    
    # Check for exact matches
    for skill in skills_vocab:
        if skill.lower() in text.lower():
            found_skills.add(skill)
    
    # Check for n-grams (up to 3 words)
    for n in range(2, 4):
        for i in range(len(tokens) - n + 1):
            ngram = ' '.join(tokens[i:i+n])
            if ngram in skills_vocab:
                found_skills.add(ngram)
    
    return sorted(found_skills)
