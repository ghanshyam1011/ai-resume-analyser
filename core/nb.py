import numpy as np

class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_log_prior_ = None
        self.feature_log_prob_ = None
        self.classes_ = None

    def fit(self, X, y):
        # X: list or array of vectors (num_docs x vocab)
        # y: list of int labels (0..K-1)
        X = np.array(X)
        y = np.array(y)
        classes = np.unique(y)
        self.classes_ = classes

        K = len(classes)
        V = X.shape[1]

        # Compute class priors
        class_count = np.array([(y == c).sum() for c in classes], dtype=float)
        self.class_log_prior_ = np.log(class_count / class_count.sum())

        # Compute smoothed likelihood P(w|c)
        # Convert normalized TF-IDF to pseudo counts by scaling (for demo)
        scale = 100.0
        counts = np.zeros((K, V), dtype=float)
        for i, c in enumerate(classes):
            Xi = X[y == c] * scale
            counts[i, :] = Xi.sum(axis=0)

        counts += self.alpha  # Laplace smoothing
        row_sums = counts.sum(axis=1, keepdims=True)
        self.feature_log_prob_ = np.log(counts / row_sums)
        return self

    def predict_proba(self, X):
        X = np.array(X)
        jll = X @ self.feature_log_prob_.T  # joint log-likelihood (up to constant)
        jll += self.class_log_prior_
        # softmax
        jll -= jll.max(axis=1, keepdims=True)
        proba = np.exp(jll)
        proba /= proba.sum(axis=1, keepdims=True)
        return proba
