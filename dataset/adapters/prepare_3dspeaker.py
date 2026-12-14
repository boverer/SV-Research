"""Adapt three official 3D-Speaker index files to the unified manifest."""

import csv
from pathlib import Path

from dataset.manifest import CSV_ENCODING, ManifestRow, validate_audio_path, validate_fields

INFO_COLUMNS = {
    "Utt-id", "Spk-id", "Seg-id", "Device", "Distance", "Dialect",
}


def _read_pair_index(path: Path, *, values_can_contain_spaces: bool) -> dict[str, str]:
    index: dict[str, str] = {}
    with path.open(encoding=CSV_ENCODING) as source:
        for line_number, line in enumerate(source, start=1):
            parts = line.split(maxsplit=1) if values_can_contain_spaces else line.split()
            if len(parts) != 2:
                raise ValueError(f"{path}:{line_number}: 索引记录必须有两项")
            utt_id, value = parts
            if utt_id in index:
                raise ValueError(f"{path}:{line_number}: 重复 Utt-id {utt_id!r}")
            index[utt_id] = value.strip()
    return index


def _read_metadata(path: Path) -> dict[str, dict[str, str]]:
    metadata: dict[str, dict[str, str]] = {}
    with path.open(encoding=CSV_ENCODING, newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if not INFO_COLUMNS.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: 缺少必要的 utt2info 列")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path}: utt2info 表头包含重复字段")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: utt2info 记录列数与表头不一致")
            utt_id = row["Utt-id"]
            if not utt_id.strip():
                raise ValueError(f"{path}:{reader.line_num}: Utt-id 为空")
            if utt_id in metadata:
                raise ValueError(f"{path}:{reader.line_num}: 重复 Utt-id {utt_id!r}")
            metadata[utt_id] = row
    return metadata


def build_manifest(
    wav_scp: Path, utt2spk: Path, utt2info: Path, audio_root: Path, split: str
) -> list[ManifestRow]:
    """Join the three indices and return validated rows in wav.scp order."""
    if not split.strip():
        raise ValueError("split 不能为空，请提供数据真实归属")
    audio_root = audio_root.resolve(strict=True)
    if not audio_root.is_dir():
        raise ValueError(f"音频根路径不是目录: {audio_root}")
    audio = _read_pair_index(wav_scp, values_can_contain_spaces=True)
    speakers = _read_pair_index(utt2spk, values_can_contain_spaces=False)
    metadata = _read_metadata(utt2info)
    if not (audio.keys() == speakers.keys() == metadata.keys()):
        raise ValueError(
            "三个原始索引的 Utt-id 集合不一致 "
            f"(wav.scp={len(audio)}, utt2spk={len(speakers)}, utt2info={len(metadata)})"
        )
    if not audio:
        raise ValueError("原始音频索引没有记录")

    rows: list[ManifestRow] = []
    for utt_id, audio_path in audio.items():
        info = metadata[utt_id]
        speaker_id = speakers[utt_id]
        if speaker_id != info["Spk-id"]:
            raise ValueError(f"Utt-id {utt_id!r} 的 Speaker ID 在两个索引中不一致")
        row = {
            "dataset_id": "3d_speaker",
            "split": split,
            "utt_id": utt_id,
            "audio_path": audio_path.replace("\\", "/"),
            "speaker_id": speaker_id,
            "segment_id": info["Seg-id"],
            "device": info["Device"],
            "distance": info["Distance"],
            "dialect": info["Dialect"],
        }
        try:
            validate_fields(row)
            validate_audio_path(row["audio_path"], audio_root=audio_root, check_exists=True)
        except (ValueError, OSError, RuntimeError) as error:
            raise ValueError(f"Utt-id {utt_id!r}: {error}") from error
        rows.append(row)
    return rows
