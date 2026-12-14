"""Read and validate the project-wide nine-column CSV format."""

import csv
from collections import Counter
from collections.abc import Sequence
from pathlib import Path, PureWindowsPath
from typing import TypedDict

FIELDS = (
    "dataset_id", "split", "utt_id", "audio_path", "speaker_id",
    "segment_id", "device", "distance", "dialect",
)
REQUIRED_FIELDS = FIELDS[:5]
METADATA_FIELDS = FIELDS[5:]
CSV_ENCODING = "utf-8-sig"
ManifestRow = dict[str, str]


class ManifestSummary(TypedDict):
    audio_count: int
    speaker_count: int
    split_counts: dict[str, int]
    metadata_missing_counts: dict[str, int]


def validate_audio_path(
    value: str, *, audio_root: Path | None = None, check_exists: bool = False
) -> None:
    """Reject unsafe path forms and, with a resolved root, verify containment."""
    path = PureWindowsPath(value)
    if (
        path.anchor
        or not path.parts
        or ".." in path.parts
        or any(part.endswith((".", " ")) or PureWindowsPath(part).is_reserved() for part in path.parts)
        or ":" in value
        or any(ord(character) < 32 for character in value)
    ):
        raise ValueError(f"audio_path 必须为安全的相对路径: {value!r}")
    if audio_root is not None:
        candidate = (audio_root / Path(*path.parts)).resolve()
        if not candidate.is_relative_to(audio_root):
            raise ValueError(f"audio_path 越过音频根目录: {value!r}")
        if check_exists and not candidate.is_file():
            raise FileNotFoundError(f"音频文件不存在: {candidate}")


def validate_fields(row: ManifestRow) -> None:
    """Ensure each required column contains a non-whitespace value."""
    empty = [field for field in REQUIRED_FIELDS if not row[field].strip()]
    if empty:
        raise ValueError(f"必需字段为空: {', '.join(empty)}")


def read_manifest(
    manifest_path: Path, *, audio_root: Path | None = None, check_audio: bool = False
) -> list[ManifestRow]:
    """Read UTF-8 CSV and check column order, row keys, and audio paths."""
    if check_audio and audio_root is None:
        raise ValueError("检查音频文件存在性时需要指定 --audio-root")
    if audio_root is not None:
        audio_root = audio_root.resolve(strict=True)
        if not audio_root.is_dir():
            raise ValueError(f"音频根路径不是目录: {audio_root}")

    rows: list[ManifestRow] = []
    keys: set[tuple[str, str, str]] = set()
    with manifest_path.open(encoding=CSV_ENCODING, newline="") as source:
        reader = csv.reader(source, strict=True)
        try:
            if next(reader, None) != list(FIELDS):
                raise ValueError(f"{manifest_path}: 表头必须依次为 {','.join(FIELDS)}")
            for values in reader:
                try:
                    if len(values) != len(FIELDS):
                        raise ValueError(f"需要 {len(FIELDS)} 列，实际为 {len(values)} 列")
                    row = dict(zip(FIELDS, values, strict=True))
                    validate_fields(row)
                    key = row["dataset_id"], row["split"], row["utt_id"]
                    if key in keys:
                        raise ValueError(f"重复样本键: {key!r}")
                    validate_audio_path(
                        row["audio_path"], audio_root=audio_root, check_exists=check_audio
                    )
                except (ValueError, OSError, RuntimeError) as error:
                    raise ValueError(f"{manifest_path}:{reader.line_num}: {error}") from error
                keys.add(key)
                rows.append(row)
        except (csv.Error, UnicodeError) as error:
            raise ValueError(f"{manifest_path}: 无法读取 UTF-8 CSV: {error}") from error
    return rows


def summarize_manifest(rows: Sequence[ManifestRow]) -> ManifestSummary:
    """Count samples, namespaced speakers, and missing metadata."""
    speakers = {(row["dataset_id"], row["speaker_id"]) for row in rows}
    return {
        "audio_count": len(rows),
        "speaker_count": len(speakers),
        "split_counts": dict(sorted(Counter(row["split"] for row in rows).items())),
        "metadata_missing_counts": {
            field: sum(not row[field].strip() for row in rows)
            for field in METADATA_FIELDS
        },
    }
