"""Build the existing General Trial from a selected manifest partition."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from math import comb
from random import Random

from dataset.manifest import ManifestRow

DEFAULT_SEED = 20261211
NONTARGET_RATIO = 5
TrialPair = tuple[str, str, str, str]


@dataclass(frozen=True)
class Sample:
    utt_id: str
    speaker_id: str
    segment_id: str
    device: str


def _pair(a: Sample, b: Sample, label: str, relation: str) -> TrialPair:
    first, second = sorted((a.utt_id, b.utt_id))
    return first, second, label, relation


def _covered(pairs: Sequence[TrialPair] | set[TrialPair]) -> set[str]:
    return {utt_id for pair in pairs for utt_id in pair[:2]}


def _positive_pairs(
    speakers: dict[str, list[Sample]], rng: Random
) -> tuple[set[TrialPair], set[TrialPair], int]:
    same: set[TrialPair] = set()
    different: set[TrialPair] = set()
    possible_different = 0
    for utterances in speakers.values():
        segments: dict[str, list[Sample]] = defaultdict(list)
        for sample in utterances:
            if sample.segment_id:
                segments[sample.segment_id].append(sample)

        for group in segments.values():
            with_device = [sample for sample in group if sample.device]
            for a, b in combinations(with_device, 2):
                if a.device != b.device:
                    same.add(_pair(a, b, "target", "same"))

        ordered = sorted(segments)
        if len(ordered) < 2:
            continue
        possible_different += comb(sum(map(len, segments.values())), 2)
        possible_different -= sum(comb(len(group), 2) for group in segments.values())
        for index, segment in enumerate(ordered):
            following = segments[ordered[(index + 1) % len(ordered)]]
            for sample in segments[segment]:
                different.add(_pair(sample, rng.choice(following), "target", "different"))
    return same, different, possible_different


def _negative_pairs(
    samples: list[Sample],
    speakers: dict[str, list[Sample]],
    requested: int,
    rng: Random,
) -> tuple[set[TrialPair], int, int]:
    ordered = sorted(speakers)
    possible = comb(len(samples), 2) - sum(comb(len(group), 2) for group in speakers.values())
    if requested > possible:
        raise ValueError(f"计划负对数量 {requested} 超过可用异人对 {possible}")

    # Selecting an index among the other speakers preserves the legacy draw order.
    speaker_index = {speaker: index for index, speaker in enumerate(ordered)}
    pairs: set[TrialPair] = set()
    for sample in samples:
        index = rng.randrange(len(ordered) - 1)
        index += index >= speaker_index[sample.speaker_id]
        other = rng.choice(speakers[ordered[index]])
        pairs.add(_pair(sample, other, "nontarget", "N/A"))
    coverage_count = len(pairs)

    attempts = 0
    while len(pairs) < requested:
        attempts += 1
        if attempts > requested * 100:
            raise ValueError("在原有采样上限内无法补足负对")
        a, b = rng.sample(samples, 2)
        if a.speaker_id != b.speaker_id:
            pairs.add(_pair(a, b, "nontarget", "N/A"))
    return pairs, coverage_count, possible


def build_general_trial(
    rows: Sequence[ManifestRow], *, dataset_id: str, split: str, seed: int = DEFAULT_SEED
) -> tuple[list[TrialPair], dict[str, object]]:
    """Build one partition's four-column trials and report observed coverage."""
    samples = [
        Sample(row["utt_id"], row["speaker_id"], row["segment_id"].strip(), row["device"].strip())
        for row in rows
        if row["dataset_id"] == dataset_id and row["split"] == split
    ]
    ids = {sample.utt_id for sample in samples}
    if len(ids) != len(samples):
        raise ValueError("所选数据范围含重复 utt_id")
    if any(not utt_id or any(char.isspace() for char in utt_id) for utt_id in ids):
        raise ValueError("Trial 端点 ID 必须非空且不含空白")
    speakers: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        speakers[sample.speaker_id].append(sample)
    if len(speakers) < 2:
        raise ValueError(f"所选范围 {dataset_id!r}/{split!r} 至少需要两名说话人")

    rng = Random(seed)
    same, different, possible_different = _positive_pairs(speakers, rng)
    requested = (len(same) + len(different)) * NONTARGET_RATIO
    negative, coverage_count, possible_negative = _negative_pairs(samples, speakers, requested, rng)
    pairs = sorted(same | different | negative)
    rng.shuffle(pairs)
    same_coverage, different_coverage = _covered(same), _covered(different)
    return pairs, {
        "dataset_id": dataset_id,
        "split": split,
        "seed": seed,
        "audio_count": len(samples),
        "speaker_count": len(speakers),
        "trial_count": len(pairs),
        "target_same": len(same),
        "target_different": len(different),
        "nontarget": len(negative),
        "requested_nontarget": requested,
        "nontarget_coverage_pair_count": coverage_count,
        "covered_audio": len(_covered(pairs)),
        "covered_by_target_same": len(same_coverage),
        "covered_by_target_different": len(different_coverage),
        "covered_by_nontarget": len(_covered(negative)),
        "without_target_same": len(ids - same_coverage),
        "without_target_different": len(ids - different_coverage),
        "missing_segment_id": sum(not sample.segment_id for sample in samples),
        "missing_device": sum(not sample.device for sample in samples),
        "possible_target_same": len(same),
        "possible_target_different": possible_different,
        "possible_nontarget": possible_negative,
        "has_both_labels": bool((same or different) and negative),
    }
