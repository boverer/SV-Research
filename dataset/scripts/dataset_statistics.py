"""Summarize validated manifest rows without reading the source indices."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    # Support direct execution by absolute path from any working directory.
    sys.path.insert(0, str(Path(__file__).parents[2]))

from dataset.manifest import ManifestRow, read_manifest, summarize_manifest


def dataset_statistics(rows: list[ManifestRow]) -> dict[str, object]:
    """Count speakers and segments within their source identity namespaces."""
    speakers = Counter((row["dataset_id"], row["speaker_id"]) for row in rows)
    segments = {
        (row["dataset_id"], row["speaker_id"], row["segment_id"])
        for row in rows if row["segment_id"].strip()
    }
    distributions = {
        field: dict(sorted(Counter(
            row[field] for row in rows if row[field].strip()
        ).items()))
        for field in ("device", "distance", "dialect")
    }
    summary = summarize_manifest(rows)
    return {
        **summary,
        "segment_count": len(segments),
        "audio_count_by_speaker": [
            {"dataset_id": dataset_id, "speaker_id": speaker_id, "audio_count": count}
            for (dataset_id, speaker_id), count in sorted(speakers.items())
        ],
        "device_counts": distributions["device"],
        "distance_counts": distributions["distance"],
        "dialect_counts": distributions["dialect"],
        "metadata_missing_rates": {
            field: count / len(rows) if rows else 0.0
            for field, count in summary["metadata_missing_counts"].items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="统计 Manifest 中的音频、说话人和元数据")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        rows = read_manifest(args.manifest)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"错误: {error}\n")
    print(json.dumps(dataset_statistics(rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
