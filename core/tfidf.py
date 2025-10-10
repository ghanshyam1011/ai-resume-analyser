import math
import re
import numpy as np
from collections import Counter
from typing import List, Union, Dict, Any

class TfidfVectorizerCustom:
    def __init__(self, min_df=1, max_df=1.0, ngram_range=(1, 1), stop_words=None):
        """
        Custom TF-IDF Vectorizer
        
        Args:
            min_df: Ignore terms that have a document frequency lower than this value
            max_df: Ignore terms that have a document frequency higher than this value (float for proportion, int for count)
            ngram_range: Tuple (min_n, max_n) for n-gram range
            stop_words: 'english' or a list of stop words to ignore
        """
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        self.stop_words = stop_words
        self.vocab_ = {}         # token -> index
        self.idf_ = None         # numpy array shape (V,)
        self.fitted_ = False
        self.stop_words_ = self._get_stop_words() if stop_words else set()
    
    def _get_stop_words(self):
        """Get stop words based on the stop_words parameter."""
        if isinstance(self.stop_words, str) and self.stop_words.lower() == 'english':
            try:
                from nltk.corpus import stopwords
                return set(stopwords.words('english'))
            except ImportError:
                import warnings
                warnings.warn("nltk not installed, using minimal stop words list")
                return {'a', 'an', 'the', 'and', 'or', 'but', 'if', 'then', 'else', 'when', 
                        'at', 'from', 'by', 'on', 'off', 'for', 'in', 'out', 'over', 'again', 
                        'further', 'thence', 'once', 'here', 'there', 'whence', 'where', 'why', 
                        'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 
                        'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 
                        'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', 
                        'should', 'now'}
        elif isinstance(self.stop_words, (list, set)):
            return set(self.stop_words)
        return set()
    
    def _get_ngrams(self, tokens: List[str]) -> List[str]:
        """Generate n-grams from tokens."""
        min_n, max_n = self.ngram_range
        ngrams = []
        
        for n in range(min_n, max_n + 1):
            for i in range(len(tokens) - n + 1):
                ngram = ' '.join(tokens[i:i+n])
                ngrams.append(ngram)
        
        return ngrams

    def fit(self, documents: List[str]):
        """
        Fit the vectorizer to the documents.
        
        Args:
            documents: List of document strings
        """
        if not documents:
            raise ValueError("Cannot fit with empty documents list")
            
        N = len(documents)
        df = Counter()
        
        # First pass: count document frequencies
        for doc in documents:
            # Tokenize and clean
            tokens = [t.lower() for t in doc.split() if t.strip()]
            
            # Generate n-grams
            ngrams = self._get_ngrams(tokens)
            
            # Count document frequencies (each term counts once per document)
            for term in set(ngrams):
                if term not in self.stop_words_:
                    df[term] += 1
        
        # Apply min_df and max_df
        max_doc_count = (self.max_df if isinstance(self.max_df, int) 
                        else int(self.max_df * N) if self.max_df <= 1.0 
                        else N)
        
        # Filter terms based on document frequency
        terms = [
            t for t, c in df.items() 
            if (c >= self.min_df and c <= max_doc_count)
        ]
        terms.sort()
        
        # Build vocabulary
        vocab = {t: i for i, t in enumerate(terms)}

        # Compute IDF with smoothing
        idf = np.zeros(len(vocab), dtype=float)
        for t, i in vocab.items():
            c = df[t]
            # Smooth IDF to avoid division by zero and negative values
            idf[i] = math.log((1 + N) / (1 + c)) + 1.0

        self.vocab_ = vocab
        self.idf_ = idf
        self.fitted_ = True
        return self

    def transform(self, documents: List[str]) -> np.ndarray:
        """
        Transform documents to TF-IDF matrix.
        
        Args:
            documents: List of document strings
            
        Returns:
            Sparse matrix of shape (n_documents, n_features)
        """
        if not self.fitted_:
            raise RuntimeError("Vectorizer not fitted")
            
        X = []
        V = len(self.vocab_)
        
        for doc in documents:
            # Tokenize and clean
            tokens = [t.lower() for t in doc.split() if t.strip()]
            
            # Generate n-grams
            ngrams = self._get_ngrams(tokens)
            
            # Count term frequencies
            counts = Counter(ngrams)
            
            # Create document vector
            vec = np.zeros(V, dtype=float)
            for t, c in counts.items():
                if t in self.vocab_:
                    idx = self.vocab_[t]
                    vec[idx] = c * self.idf_[idx]  # TF * IDF (raw TF)
            
            # L2 normalize the vector
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            X.append(vec)
            
        return np.array(X)
    
    def get_feature_names_out(self) -> List[str]:
        """Get feature names (terms) from the vocabulary."""
        if not self.fitted_:
            raise RuntimeError("Vectorizer not fitted")
        return [term for term, _ in sorted(self.vocab_.items(), key=lambda x: x[1])]

    def fit_transform(self, documents: List[str]) -> np.ndarray:
        """
        Fit the vectorizer and transform the documents.
        
        Args:
            documents: List of document strings
            
        Returns:
            Sparse matrix of shape (n_documents, n_features)
        """
        self.fit(documents)
        return self.transform(documents)
