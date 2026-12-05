"""Fit a small rank-fusion grid using validation corruption labels only."""

import numpy as np
from scipy.stats import rankdata

from .baselines import validation_quality
from .graphs import off_diagonal


def normalized_tail_rank(score):
    """Put all signals on a shared scale with extra resolution at the top."""
    mask = off_diagonal(len(score))
    ranks = rankdata(score[mask], method="average") / (mask.sum() + 1)
    values = -np.log1p(-ranks)
    output = np.zeros_like(score, dtype=np.float64)
    output[mask] = values
    return output


def select_fusion(scores, validation):
    geographic = normalized_tail_rank(scores["geographic"])
    pearson = normalized_tail_rank(scores["pearson"])
    attention = normalized_tail_rank(scores["cpiri_stability"])
    candidates = []
    for distance_weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        base = distance_weight * geographic + (1 - distance_weight) * pearson
        quality = validation_quality(base, validation)
        candidates.append((quality, distance_weight, base))
    quality, distance_weight, base = max(candidates, key=lambda entry: entry[0])
    scores = {"distance_pearson_fusion": base}
    settings = {"distance_pearson_fusion": {
        "distance_weight": distance_weight, "cpiri_weight": 0.0,
        "validation_macro_ap": quality,
    }}
    # Keep the distance/Pearson mix fixed for the attention ablation.
    candidates = [(quality, 0.0, base)]
    for attention_weight in (0.05, 0.1, 0.2):
        mixed = (1 - attention_weight) * base + attention_weight * attention
        candidates.append((validation_quality(mixed, validation), attention_weight, mixed))
    quality, attention_weight, mixed = max(candidates, key=lambda entry: entry[0])
    scores["fusion_with_cpiri_option"] = mixed
    settings["fusion_with_cpiri_option"] = {
        "distance_weight": distance_weight, "cpiri_weight": attention_weight,
        "validation_macro_ap": quality,
    }
    return scores, settings
