import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ManualPCA(TransformerMixin, BaseEstimator):
    """PCA using the covariance matrix and eigenvectors"""

    def __init__(self, retained_variance=0.95):
        self.retained_variance = retained_variance

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
            raise ValueError("PCA needs a 2D matrix with at least 2 rows")
        if not np.isfinite(X).all():
            raise ValueError("PCA input must contain only finite numbers")
        if not 0 < self.retained_variance < 1:
            raise ValueError("retained_variance must be between 0 and 1")

        self.n_features_in_ = X.shape[1]

        # 1. Mean-centering the training data 
        self.mean_ = X.mean(axis=0)
        centered = X - self.mean_

        # 2. Covariance matrix
        covariance = centered.T @ centered / (len(X) - 1)

        # 3. Eigenvectors = new axes; eigenvalues = variances along those axes.
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)

        # 4. Put principal components in order of eigenvalues in decresing order
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order], 0.0)
        eigenvectors = eigenvectors[:, order]

        # 5. Keep the smallest number of PCs for the demanded variance
        total_variance = eigenvalues.sum()
        if total_variance <= 1e-15:
            ratios = np.zeros_like(eigenvalues)
            number_to_keep = 1
        else:
            ratios = eigenvalues / total_variance
            cumulative = np.cumsum(ratios)
            number_to_keep = int(np.searchsorted(cumulative, self.retained_variance) + 1)

        self.n_components_ = number_to_keep
        self.components_ = eigenvectors[:, :number_to_keep].T
        self.explained_variance_ratio_ = ratios[:number_to_keep]
        return self

    def transform(self, X):
        if not hasattr(self, "components_"):
            raise ValueError("Call fit() on training data before transform()")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Input must have the same feature columns as training")
        if not np.isfinite(X).all():
            raise ValueError("PCA input must contain only finite numbers")

        # 6. Projection of features
        return (X - self.mean_) @ self.components_.T