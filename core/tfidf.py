import math
import numpy as np
from collections import Counter

class TfidfVectorizerCustom:
    def __init__(self, min_df=1):
        self.min_df = min_df
        self.vocab_ = {}         # token -> index
        self.idf_ = None         # numpy array shape (V,)
        self.fitted_ = False

    def fit(self, documents):
        # documents: list of strings
        N = len(documents)
        df = Counter()
        for doc in documents:
            tokens = set(doc.split())
            for t in tokens:
                df[t] += 1

        # Build vocab with min_df
        vocab = {}
        terms = [t for t, c in df.items() if c >= self.min_df]
        terms.sort()
        for i, t in enumerate(terms):
            vocab[t] = i

        # Compute IDF
        idf = np.zeros(len(vocab), dtype=float)
        for t, i in vocab.items():
            c = df[t]
            idf[i] = math.log((1 + N) / (1 + c)) + 1.0  # smooth idf

        self.vocab_ = vocab
        self.idf_ = idf
        self.fitted_ = True
        return self

    def transform(self, documents):
        if not self.fitted_:
            raise RuntimeError("Vectorizer not fitted")
        X = []
        V = len(self.vocab_)
        for doc in documents:
            counts = Counter(doc.split())
            vec = np.zeros(V, dtype=float)
            for t, c in counts.items():
                idx = self.vocab_.get(t)
                if idx is not None:
                    vec[idx] = c * self.idf_[idx]  # TF * IDF (raw TF)
            # L2 normalize
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            X.append(vec)
        return X

    def fit_transform(self, documents):
        self.fit(documents)
        return self.transform(documents)
