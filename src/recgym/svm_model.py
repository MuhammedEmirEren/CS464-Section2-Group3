from time import perf_counter

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import extract_features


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
            # Keep the smallest valid count even when a threshold differs by roundoff.
            tolerance = np.finfo(ratios.dtype).eps * len(ratios)
            number_to_keep = int(np.searchsorted(cumulative + tolerance, self.retained_variance) + 1)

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

class ManualFeatureSelection(TransformerMixin, BaseEstimator):
    """Filtering method is chosen as ranking each feature with a multiclass ANOVA F-score."""

    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) < 3 or X.shape[1] < 1:
            raise ValueError("Feature selection needs a 2D training matrix")
        if not np.isfinite(X).all():
            raise ValueError("Feature selection input must be finite")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("Provide one training label per feature row")
        if not isinstance(self.k, (int, np.integer)) or isinstance(self.k, (bool, np.bool_)) or not 1 <= self.k <= X.shape[1]:
            raise ValueError("k must be an integer between 1 and the number of features")

        classes = np.unique(y)
        if len(classes) < 2 or len(X) <= len(classes):
            raise ValueError("Need at least two classes and more rows than classes")

        self.n_features_in_ = X.shape[1]
        # ANOVA is shift-invariant. This makes globally constant columns zero.
        X = X - X[0]
        overall_mean = X.mean(axis=0)
        between = np.zeros(X.shape[1])
        within = np.zeros(X.shape[1])

        # Compute ANOVA variations for EACH feature column separately
        for label in classes:
            group = X[y == label]
            offsets = group - group[0]
            mean_offset = offsets.mean(axis=0)
            group_mean = group[0] + mean_offset
            between += len(group) * (group_mean - overall_mean) ** 2
            within += ((offsets - mean_offset) ** 2).sum(axis=0)

        # F = variance BETWEEN classes / variance WITHIN classes
        numerator = between / (len(classes) - 1)
        denominator = within / (len(X) - len(classes))
        self.scores_ = np.divide(
            numerator, denominator,
            out=np.zeros_like(numerator), where=denominator > 0
        )
        # Perfectly discriminating features: no within-class variation.
        self.scores_[(denominator == 0) & (numerator > 0)] = np.inf

        # Sorting from highest score to lowest
        ranked = np.argsort(-self.scores_, kind="stable")
        self.selected_indices_ = np.sort(ranked[:self.k])
        return self

    def transform(self, X):
        if not hasattr(self, "selected_indices_"):
            raise ValueError("Call fit() on training data before transform()")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Input must have the same feature columns as training")
        if not np.isfinite(X).all():
            raise ValueError("Feature selection input must be finite")
        return X[:, self.selected_indices_]

    def get_support(self):
        """Boolean array indicating which original columns were selected."""
        if not hasattr(self, "selected_indices_"):
            raise ValueError("Call fit() first")
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.selected_indices_] = True
        return mask

def make_preprocessor(reduction="none", *, retained_variance=0.95, k=None):
    """Standardize features, then optionally use OUR PCA or selection."""
    if reduction == "none":
        reducer = "passthrough"
    elif reduction == "pca":
        reducer = ManualPCA(retained_variance=retained_variance)
    elif reduction == "selection":
        if k is None:
            raise ValueError("Choose k for feature selection, e.g. k=20")
        reducer = ManualFeatureSelection(k=k)
    else:
        raise ValueError("reduction must be 'none', 'pca', or 'selection'")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("reducer", reducer),
    ])


def get_reduction_info(fitted_preprocessor, feature_names):
    """Return the reduction details for the experiment results table."""
    feature_names = list(feature_names)
    original_count = fitted_preprocessor.named_steps["scaler"].n_features_in_
    if len(feature_names) != original_count:
        raise ValueError("feature_names must match training feature columns")

    reducer = fitted_preprocessor.named_steps["reducer"]
    if reducer == "passthrough":
        return {
            "reduction": "none",
            "original_count": original_count,
            "retained_count": original_count,
            "output_names": feature_names,
        }
    if isinstance(reducer, ManualPCA):
        return {
            "reduction": "pca",
            "original_count": original_count,
            "retained_count": reducer.n_components_,
            "output_names": [f"PC{i + 1}" for i in range(reducer.n_components_)],
            "explained_variance_ratio": float(reducer.explained_variance_ratio_.sum()),
        }
    if isinstance(reducer, ManualFeatureSelection):
        return {
            "reduction": "selection",
            "original_count": original_count,
            "retained_count": len(reducer.selected_indices_),
            "output_names": [feature_names[i] for i in reducer.selected_indices_],
        }
    raise ValueError("Unrecognized reduction method")

class SVMModel:
    def __init__(self, pipeline, channels, sample_rate_hz,
                 feature_set, motion, feature_names):
        self.pipeline = pipeline
        self.channels = list(channels)
        self.sample_rate_hz = sample_rate_hz
        self.feature_set = feature_set
        self.motion = motion
        self.feature_names = list(feature_names)

    def predict(self, X_raw, *, channels):
        """Predict one integer activity label for each raw sensor window."""
        if list(channels) != self.channels:
            raise ValueError(
                "Sensor channels must match the training names and order. "
                f"Expected {self.channels}, received {list(channels)}."
            )

        features, feature_names = extract_features(
            X_raw,
            channels,
            self.sample_rate_hz,
            feature_set=self.feature_set,
            motion=self.motion,
        )
        if feature_names != self.feature_names:
            raise ValueError("Extracted feature columns differ from training")

        return self.pipeline.predict(features)

    def reduction_info(self):
        """Describe which features or principal components were retained."""
        return get_reduction_info(self.pipeline, self.feature_names)

def fit_svm(
    data,
    *,
    feature_set="combined",
    motion="axes",
    reduction="none",
    C=1.0,
    gamma="scale",
    retained_variance=0.95,
    k=None,
):
    train = data["train"]
    channels = list(data["channels"])
    sample_rate_hz = data["config"]["data"]["sample_rate_hz"]

    # Each raw window becomes one fixed-length numerical feature vector.
    extraction_start = perf_counter()
    F_train, feature_names = extract_features(
        train["X_raw"],
        channels,
        sample_rate_hz,
        feature_set=feature_set,
        motion=motion,
    )
    extraction_seconds = perf_counter() - extraction_start
    y_train = np.asarray(train["y"])

    if y_train.ndim != 1 or len(y_train) != len(F_train):
        raise ValueError("Training labels must match training feature rows")
    if len(np.unique(y_train)) < 2:
        raise ValueError("An SVM needs at least two classes in training")
    preprocessor = make_preprocessor(
        reduction=reduction,
        retained_variance=retained_variance,
        k=k,
    )

    # Kernel Trick application
    svm = SVC(kernel="rbf", C=C, gamma=gamma)

    pipeline = Pipeline([
        *preprocessor.steps,
        ("svm", svm),
    ])
    fit_start = perf_counter()
    pipeline.fit(F_train, y_train)
    fit_seconds = perf_counter() - fit_start

    model = SVMModel(
        pipeline=pipeline,
        channels=channels,
        sample_rate_hz=sample_rate_hz,
        feature_set=feature_set,
        motion=motion,
        feature_names=feature_names,
    )
    model.extraction_seconds = extraction_seconds
    model.fit_seconds = fit_seconds
    return model
