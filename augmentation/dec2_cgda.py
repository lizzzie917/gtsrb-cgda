"""Dec 2 CGDA: baseline-anchored, noise-shrunk, top-k class probabilities."""
import json
from pathlib import Path

import numpy as np
import torchvision.transforms as T
from augmentation.basic import MEAN, STD

P_SEC = 0.30  # blur/perspective fixed at the E1 level for every class and regime


def build_transform_with_prob(p: float, size: int = 64):
    """E1 operators; only rotation and jitter scale with p. At p=0.5 this equals E1's transform."""
    return T.Compose([
        T.Resize((size, size)),
        T.RandomApply([T.RandomRotation(10)], p=p),
        T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.2)], p=p),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=P_SEC),
        T.RandomPerspective(distortion_scale=0.1, p=P_SEC),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def cgda_probs(C_sum: np.ndarray, n_seeds: int = 3, p_min: float = 0.50, p_max: float = 0.75,
               top_k: int = 10, k: float = 60.0) -> np.ndarray:
    """Every class keeps p_min (=E1); the top-k classes by shrunk 1-F1 get p_max."""
    tp, r, p = np.diag(C_sum), C_sum.sum(1), C_sum.sum(0)
    s = 1 - 2 * tp / np.maximum(r + p, 1)
    n = r / n_seeds  # per-seed val support; classes with 1-2 val tracks are shrunk most
    s = (n * s + k * s.mean()) / (n + k)
    probs = np.full(len(s), p_min)
    probs[np.argsort(-s)[:top_k]] = p_max
    return probs


def load_dec2_probs(path: str = "results/analysis/E1_baseline_val_confusion.json") -> np.ndarray:
    """Guidance comes from the earlier 25-epoch, 3-seed E1 runs (independent of the new E1)."""
    C = np.array(json.loads(Path(path).read_text())["val_confusion_matrix_sum"])
    return cgda_probs(C)


def budget_matched_p(probs: np.ndarray, train_targets) -> float:
    """E2's uniform p: average p_c over training samples (= frequency-weighted mean)."""
    return float(np.mean(probs[np.asarray(train_targets)]))
