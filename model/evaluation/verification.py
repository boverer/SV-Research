"""Embedding extraction and explicit Trial alignment for speaker verification."""

import csv
from pathlib import Path

import numpy as np
import torch
from kaldiio import ReadHelper, WriteHelper
from sklearn.preprocessing import normalize
from torch import nn
from tqdm import tqdm

from model.datasets.speaker_dataset import SpeakerDataset
from model.upstream import use_speakerlab

use_speakerlab()
from speakerlab.models.eres2net.ERes2Net import ERes2Net
from speakerlab.utils.score_metrics import compute_c_norm, compute_eer, compute_pmiss_pfa_rbst

Trial = tuple[str, str, int]


def read_trials(path: Path) -> list[Trial]:
    """Read General TXT/TSV or official three-column Trial text."""
    trials: list[Trial] = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        records = (csv.reader(source, delimiter="\t", strict=True)
                   if path.suffix.lower() == ".tsv" else (line.split() for line in source))
        for line_number, values in enumerate(records, start=1):
            if line_number == 1 and values == ["utt1", "utt2", "speaker_label", "segment_relation"]:
                continue
            if len(values) not in (3, 4) or not values[0] or not values[1]:
                raise ValueError(f"{path}:{line_number}: expected three or four Trial columns")
            first, second, label = values[:3]
            if label not in ("target", "nontarget", "1", "0"):
                raise ValueError(f"{path}:{line_number}: invalid Trial label {label!r}")
            trials.append((first, second, int(label in ("target", "1"))))
    if not trials:
        raise ValueError(f"No Trial pairs in {path}")
    return trials


def load_embedding_model(recipe: dict, checkpoint: Path, device: torch.device) -> nn.Module:
    """Load an explicit ERes2Net state dictionary and switch to evaluation mode."""
    model = ERes2Net(**recipe["model"]).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.eval()


@torch.inference_mode()
def extract_embeddings(
    dataset: SpeakerDataset, model: nn.Module, device: torch.device, required: set[str]
) -> dict[str, np.ndarray]:
    """Extract full-utterance embeddings for precisely the Trial endpoints."""
    by_id = {row["utt_id"]: index for index, row in enumerate(dataset.records)}
    if dataset.mode != "eval":
        raise ValueError("Embedding extraction requires the evaluation audio policy")
    if missing := required - by_id.keys():
        raise ValueError(f"{len(missing)} Trial IDs missing from manifest, e.g. {min(missing)!r}")
    model.eval()
    embeddings = {}
    for utt_id in tqdm(sorted(required), desc="Embeddings", unit="utt"):
        features, observed = dataset[by_id[utt_id]]
        if utt_id != observed:
            raise ValueError(f"Embedding ID mismatch: {utt_id!r} != {observed!r}")
        embeddings[utt_id] = model(features.unsqueeze(0).to(device))[0].cpu().numpy()
    return embeddings


def write_embeddings(directory: Path, embeddings: dict[str, np.ndarray]) -> None:
    """Save Kaldi ARK/SCP using Manifest utt_id, without overwriting existing files."""
    ark = directory / "embeddings.ark"
    scp = directory / "embeddings.scp"
    if ark.exists() or scp.exists():
        raise FileExistsError(f"Embedding output already exists in {directory}")
    if any(not key or any(char.isspace() for char in key) for key in embeddings):
        raise ValueError("Kaldi embedding keys must be nonempty and contain no whitespace")
    with WriteHelper(f"ark,scp:{ark},{scp}") as writer:
        for key, vector in embeddings.items():
            writer(key, vector)


def read_embeddings(directory: Path) -> dict[str, np.ndarray]:
    """Read saved ARKs and reject ambiguous utt_id keys across shards."""
    paths = sorted(directory.glob("*.ark"))
    if not paths:
        raise FileNotFoundError(f"No embedding ARKs in {directory}")
    embeddings = {}
    for path in paths:
        with ReadHelper(f"ark:{path}") as reader:
            for key, value in reader:
                if key in embeddings:
                    raise ValueError(f"Duplicate embedding key: {key!r}")
                embeddings[key] = value
    return embeddings


def score_trials(
    trials: list[Trial], embeddings: dict[str, np.ndarray], *,
    p_target: float = 0.01, c_miss: float = 1.0, c_fa: float = 1.0
) -> tuple[np.ndarray, dict]:
    """Compute cosine scores in Trial order and reuse the upstream SV metrics."""
    if not 0 < p_target < 1 or not c_miss > 0 or not c_fa > 0:
        raise ValueError("Invalid minDCF prior or costs")
    keys = sorted({key for first, second, _ in trials for key in (first, second)})
    indices = {key: index for index, key in enumerate(keys)}
    if missing := indices.keys() - embeddings.keys():
        raise ValueError(f"{len(missing)} Trial IDs missing embeddings, e.g. {min(missing)!r}")
    labels = np.asarray([label for _, _, label in trials])
    if set(labels) != {0, 1}:
        raise ValueError("EER and minDCF require both target and nontarget trials")
    matrix = np.stack([embeddings[key] for key in keys])
    if matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Expected finite embedding vectors of a common dimension")
    if np.any(np.linalg.norm(matrix, axis=1) == 0):
        raise ValueError("Cannot score zero-norm embeddings")
    unit = normalize(matrix)
    scores = np.empty(len(trials), dtype=unit.dtype)
    for start in range(0, len(trials), 8192):
        batch = trials[start:start + 8192]
        left = [indices[first] for first, _, _ in batch]
        right = [indices[second] for _, second, _ in batch]
        scores[start:start + len(batch)] = np.einsum("ij,ij->i", unit[left], unit[right])
    fnr, fpr = compute_pmiss_pfa_rbst(scores, labels)
    # Equal scores share a threshold. Include the all-accepted operating point
    # so the upstream EER interpolator can handle the first threshold crossing.
    ordered = np.sort(scores)
    threshold_ends = np.r_[ordered[1:] != ordered[:-1], True]
    fnr = np.r_[0.0, fnr[threshold_ends]]
    fpr = np.r_[1.0, fpr[threshold_ends]]
    return scores, {
        "eer_percent": float(100 * compute_eer(fnr, fpr)),
        "min_dcf": float(compute_c_norm(fnr, fpr, p_target, c_miss, c_fa)),
        "p_target": p_target, "c_miss": c_miss, "c_fa": c_fa,
        "trial_count": len(trials), "target_count": int(labels.sum()),
    }
