"""k-mer frequency centroid classifier for sequence taxonomic baseline."""

from __future__ import annotations

import itertools
from typing import Dict, Iterable, List, Optional, Tuple, Union
import numpy as np


class KmerCentroidClassifier:
    """Taxonomic classifier based on k-mer frequency cosine centroids."""

    def __init__(self, k: int = 6):
        self.k = k
        # Map all 4^k canonical k-mers to indices
        bases = ["A", "C", "G", "T"]
        self.kmer_to_idx = {
            "".join(kmer): i for i, kmer in enumerate(itertools.product(bases, repeat=k))
        }
        self.num_kmers = len(self.kmer_to_idx)
        self.centroids: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None
        self.class_to_row: Dict[int, int] = {}

    def count_kmers(self, sequence: str) -> np.ndarray:
        """Count k-mers in uppercase sequence, ignoring non-ACGT characters."""
        seq = sequence.strip().upper()
        counts = np.zeros(self.num_kmers, dtype=np.float32)
        k = self.k
        for i in range(len(seq) - k + 1):
            kmer = seq[i : i + k]
            idx = self.kmer_to_idx.get(kmer)
            if idx is not None:
                counts[idx] += 1.0
        norm = np.linalg.norm(counts)
        if norm > 0:
            counts /= norm
        return counts

    def fit(
        self,
        sequences: Iterable[str],
        labels: Iterable[int],
    ) -> "KmerCentroidClassifier":
        """Fit class centroids from training sequences and labels."""
        seq_list = list(sequences)
        lbl_list = list(labels)
        if len(seq_list) != len(lbl_list):
            raise ValueError("Mismatched counts for sequences and labels")

        unique_classes = np.unique(lbl_list)
        self.classes_ = unique_classes
        self.class_to_row = {int(c): i for i, c in enumerate(unique_classes)}
        n_classes = len(unique_classes)

        centroids = np.zeros((n_classes, self.num_kmers), dtype=np.float32)
        counts = np.zeros(n_classes, dtype=np.float32)

        for seq, lbl in zip(seq_list, lbl_list):
            c_idx = self.class_to_row[int(lbl)]
            vec = self.count_kmers(seq)
            centroids[c_idx] += vec
            counts[c_idx] += 1.0

        for i in range(n_classes):
            if counts[i] > 0:
                centroids[i] /= counts[i]
            norm = np.linalg.norm(centroids[i])
            if norm > 0:
                centroids[i] /= norm

        self.centroids = centroids
        return self

    def predict(self, sequences: Iterable[str]) -> np.ndarray:
        """Predict class label for sequences via cosine similarity to centroids."""
        if self.centroids is None or self.classes_ is None:
            raise RuntimeError("Classifier is not fitted")

        predictions = []
        for seq in sequences:
            vec = self.count_kmers(seq)
            if np.all(vec == 0.0):
                predictions.append(-1)
                continue
            sims = self.centroids.dot(vec)
            best_idx = int(np.argmax(sims))
            predictions.append(int(self.classes_[best_idx]))

        return np.asarray(predictions, dtype=np.int64)


_BASE_LUT = np.full(256, -1, dtype=np.int16)
_BASE_LUT[ord("A")] = 0
_BASE_LUT[ord("a")] = 0
_BASE_LUT[ord("C")] = 1
_BASE_LUT[ord("c")] = 1
_BASE_LUT[ord("G")] = 2
_BASE_LUT[ord("g")] = 2
_BASE_LUT[ord("T")] = 3
_BASE_LUT[ord("t")] = 3


def extract_kmer_counts_matrix(sequences: Iterable[str], k: int = 6):
    """Extract a sparse CSR matrix (N, 4^k) of valid A/C/G/T k-mer counts."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    from scipy import sparse

    seq_list = [s.strip() for s in sequences]
    n_seqs = len(seq_list)
    num_kmers = 4 ** k
    if n_seqs == 0:
        return sparse.csr_matrix((0, num_kmers), dtype=np.float32)

    # Fast 2D vectorized path when all sequences share the same length >= k (e.g. 512 bp)
    first_len = len(seq_list[0])
    if first_len >= k and all(len(s) == first_len for s in seq_list):
        joined = "".join(seq_list).encode("ascii", errors="ignore")
        if len(joined) == n_seqs * first_len:
            arr = _BASE_LUT[np.frombuffer(joined, dtype=np.uint8).reshape(n_seqs, first_len)]
            n_win = first_len - k + 1
            bad = (arr < 0).astype(np.int32)
            cs = np.empty((n_seqs, first_len + 1), dtype=np.int32)
            cs[:, 0] = 0
            np.cumsum(bad, axis=1, out=cs[:, 1:])
            valid_win = (cs[:, k:] - cs[:, :n_win]) == 0

            h = np.zeros((n_seqs, n_win), dtype=np.int32)
            arr_pos = np.maximum(arr, 0).astype(np.int32, copy=False)
            for offset in range(k):
                h = (h << 2) | arr_pos[:, offset : offset + n_win]

            r_idx, w_idx = np.nonzero(valid_win)
            if r_idx.size == 0:
                return sparse.csr_matrix((n_seqs, num_kmers), dtype=np.float32)
            c_idx = h[r_idx, w_idx]
            return sparse.csr_matrix(
                (np.ones(r_idx.size, dtype=np.float32), (r_idx.astype(np.int32, copy=False), c_idx)),
                shape=(n_seqs, num_kmers),
                dtype=np.float32,
            )

    # Variable-length fallback
    weights = (4 ** np.arange(k - 1, -1, -1, dtype=np.int64))
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    data: list[np.ndarray] = []

    for row_idx, raw_seq in enumerate(seq_list):
        encoded = _BASE_LUT[np.frombuffer(raw_seq.encode("ascii", errors="ignore"), dtype=np.uint8)]
        if encoded.size < k:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(encoded, k)
        valid_mask = np.all(windows >= 0, axis=1)
        if not np.any(valid_mask):
            continue
        valid_windows = windows[valid_mask].astype(np.int64, copy=False)
        kmer_ids = valid_windows @ weights
        uniq, cnts = np.unique(kmer_ids, return_counts=True)
        rows.append(np.full(uniq.size, row_idx, dtype=np.int32))
        cols.append(uniq.astype(np.int32, copy=False))
        data.append(cnts.astype(np.float32, copy=False))

    if not rows:
        return sparse.csr_matrix((n_seqs, num_kmers), dtype=np.float32)
    return sparse.csr_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_seqs, num_kmers),
        dtype=np.float32,
    )


def _scores_to_top_k(
    scores: np.ndarray,
    classes: np.ndarray,
    valid_mask: np.ndarray,
    top_k: int,
) -> np.ndarray:
    n_samples = scores.shape[0]
    n_classes = classes.shape[0]
    out = np.full((n_samples, top_k), -1, dtype=np.int64)
    k_eff = min(top_k, n_classes)
    if k_eff == 0:
        return out
    for i in range(n_samples):
        if not valid_mask[i]:
            continue
        row = scores[i]
        if k_eff < n_classes:
            part = np.argpartition(-row, k_eff - 1)[:k_eff]
            order = part[np.lexsort((classes[part], -row[part]))]
        else:
            order = np.lexsort((classes, -row))
        out[i, :k_eff] = classes[order]
    return out


class _BaseSklearnKmerClassifier:
    """Shared streaming fit/predict/top-k logic for sparse k-mer frequency models."""

    def __init__(self, k: int = 6):
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k = int(k)
        self.num_kmers = 4 ** self.k
        self._model = None

    def _transform(self, sequences: Iterable[str]):
        X = extract_kmer_counts_matrix(sequences, k=self.k)
        row_sums = np.asarray(X.sum(axis=1)).ravel()
        return X, row_sums > 0

    def _validate_xy(self, sequences: Iterable[str], labels: Iterable[int]) -> Tuple[List[str], np.ndarray]:
        seq_list = list(sequences)
        lbl_arr = np.asarray(list(labels), dtype=np.int64)
        if len(seq_list) != len(lbl_arr):
            raise ValueError("Mismatched counts for sequences and labels")
        return seq_list, lbl_arr

    def fit(self, sequences: Iterable[str], labels: Iterable[int]):
        seq_list, lbl_arr = self._validate_xy(sequences, labels)
        X, _ = self._transform(seq_list)
        self._model.fit(X, lbl_arr)
        return self

    def partial_fit(
        self,
        sequences: Iterable[str],
        labels: Iterable[int],
        classes: Optional[Iterable[int]] = None,
    ):
        seq_list, lbl_arr = self._validate_xy(sequences, labels)
        X, _ = self._transform(seq_list)
        if classes is not None:
            self._model.partial_fit(X, lbl_arr, classes=np.asarray(list(classes), dtype=np.int64))
        else:
            self._model.partial_fit(X, lbl_arr)
        return self

    def _score_matrix(self, X) -> np.ndarray:
        if hasattr(self._model, "predict_log_proba"):
            return np.asarray(self._model.predict_log_proba(X), dtype=np.float64)
        raw = np.asarray(self._model.decision_function(X), dtype=np.float64)
        if raw.ndim == 1:
            return np.stack([-raw, raw], axis=1)
        return raw

    def predict_top_k(self, sequences: Iterable[str], top_k: int = 5) -> np.ndarray:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if not hasattr(self._model, "classes_"):
            raise RuntimeError("Classifier is not fitted")
        X, valid_mask = self._transform(sequences)
        if X.shape[0] == 0:
            return np.empty((0, top_k), dtype=np.int64)
        scores = self._score_matrix(X)
        classes = np.asarray(self._model.classes_, dtype=np.int64)
        return _scores_to_top_k(scores, classes, valid_mask, top_k=top_k)

    def predict(self, sequences: Iterable[str]) -> np.ndarray:
        top1 = self.predict_top_k(sequences, top_k=1)
        return top1[:, 0].astype(np.int64, copy=False)


class KmerMultinomialNBClassifier(_BaseSklearnKmerClassifier):
    """Streaming Multinomial Naive Bayes classifier on k-mer count vectors.

    Uses sparse class-by-feature accumulation (avoiding sklearn's dense label_binarize
    overhead for 13,683 classes) and computes log-probabilities lazily once before
    prediction. Mathematically equivalent to sklearn.naive_bayes.MultinomialNB.
    """

    def __init__(self, k: int = 6, alpha: float = 1.0):
        super().__init__(k=k)
        self.alpha = float(alpha)
        self.classes_: Optional[np.ndarray] = None
        self._class_to_idx: Dict[int, int] = {}
        self._contiguous_zero_based: bool = False
        self.class_count_: Optional[np.ndarray] = None
        self.feature_count_: Optional[np.ndarray] = None
        self._feature_log_prob_: Optional[np.ndarray] = None
        self._class_log_prior_: Optional[np.ndarray] = None

    def _init_classes(self, classes: np.ndarray) -> None:
        uniq = np.unique(np.asarray(classes, dtype=np.int64))
        self.classes_ = uniq
        self._contiguous_zero_based = bool(
            uniq.size > 0 and uniq[0] == 0 and uniq[-1] == uniq.size - 1 and np.array_equal(uniq, np.arange(uniq.size, dtype=np.int64))
        )
        self._class_to_idx = {} if self._contiguous_zero_based else {int(c): i for i, c in enumerate(uniq)}
        self.class_count_ = np.zeros(uniq.size, dtype=np.float64)
        self.feature_count_ = np.zeros((uniq.size, self.num_kmers), dtype=np.float64)
        self._feature_log_prob_ = None
        self._class_log_prior_ = None

    def fit(self, sequences: Iterable[str], labels: Iterable[int]):
        seq_list, lbl_arr = self._validate_xy(sequences, labels)
        self._init_classes(lbl_arr)
        return self.partial_fit(seq_list, lbl_arr)

    def partial_fit(
        self,
        sequences: Iterable[str],
        labels: Iterable[int],
        classes: Optional[Iterable[int]] = None,
    ):
        from scipy import sparse

        seq_list, lbl_arr = self._validate_xy(sequences, labels)
        if self.classes_ is None:
            if classes is None:
                self._init_classes(lbl_arr)
            else:
                self._init_classes(np.asarray(list(classes), dtype=np.int64))

        if len(seq_list) == 0:
            return self

        X, _ = self._transform(seq_list)
        if self._contiguous_zero_based:
            idx = lbl_arr
        else:
            idx = np.fromiter((self._class_to_idx[int(c)] for c in lbl_arr), dtype=np.int64, count=lbl_arr.size)

        self.class_count_ += np.bincount(idx, minlength=self.classes_.size)
        uniq_c, inv = np.unique(idx, return_inverse=True)
        Y_T = sparse.csr_matrix(
            (np.ones(idx.size, dtype=np.float32), (inv.astype(np.int32, copy=False), np.arange(idx.size, dtype=np.int32))),
            shape=(uniq_c.size, idx.size),
        )
        self.feature_count_[uniq_c] += (Y_T @ X).toarray()
        self._feature_log_prob_ = None
        self._class_log_prior_ = None
        return self

    def _ensure_log_params(self) -> None:
        if self.classes_ is None or self.feature_count_ is None or self.class_count_ is None:
            raise RuntimeError("Classifier is not fitted")
        if self._feature_log_prob_ is not None and self._class_log_prior_ is not None:
            return
        smoothed_fc = self.feature_count_ + self.alpha
        smoothed_cc = smoothed_fc.sum(axis=1, keepdims=True)
        self._feature_log_prob_ = (np.log(smoothed_fc) - np.log(smoothed_cc)).astype(np.float32)
        total = float(self.class_count_.sum())
        with np.errstate(divide="ignore"):
            self._class_log_prior_ = np.log(self.class_count_ / total).astype(np.float32)

    def predict_top_k(self, sequences: Iterable[str], top_k: int = 5) -> np.ndarray:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        self._ensure_log_params()
        X, valid_mask = self._transform(sequences)
        n_samples = X.shape[0]
        if n_samples == 0:
            return np.empty((0, top_k), dtype=np.int64)
        out = np.full((n_samples, top_k), -1, dtype=np.int64)
        chunk_size = 2048
        log_prob_T = self._feature_log_prob_.T
        prior = self._class_log_prior_
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            scores = np.asarray(X[start:end] @ log_prob_T, dtype=np.float32) + prior
            out[start:end] = _scores_to_top_k(scores, self.classes_, valid_mask[start:end], top_k=top_k)
        return out


class KmerLogisticRegressionClassifier(_BaseSklearnKmerClassifier):
    """Streaming multinomial logistic regression (SGD log-loss) on k-mer frequencies."""

    def __init__(self, k: int = 6, alpha: float = 1e-4, random_state: int = 42, max_iter: int = 1000):
        super().__init__(k=k)
        from sklearn.linear_model import SGDClassifier

        self.alpha = float(alpha)
        self.random_state = int(random_state)
        self.max_iter = int(max_iter)
        self._model = SGDClassifier(
            loss="log_loss",
            alpha=self.alpha,
            random_state=self.random_state,
            max_iter=self.max_iter,
        )

    def _transform(self, sequences: Iterable[str]):
        from sklearn.preprocessing import normalize

        X = extract_kmer_counts_matrix(sequences, k=self.k)
        row_sums = np.asarray(X.sum(axis=1)).ravel()
        valid_mask = row_sums > 0
        if np.any(valid_mask):
            X = normalize(X, norm="l2", axis=1, copy=False)
        return X, valid_mask

