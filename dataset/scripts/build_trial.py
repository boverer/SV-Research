"""Build the existing General Trial directly from a unified manifest."""

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parents[2]))

from dataset.general_trial import DEFAULT_SEED, build_general_trial
from dataset.manifest import read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="从九列 Manifest 构建现有 General Trial")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, required=True, help="必须是尚不存在的输出目录")
    args = parser.parse_args()

    try:
        if args.output_dir.exists() or args.output_dir.is_symlink():
            raise FileExistsError(f"输出目录已存在: {args.output_dir}")
        rows = read_manifest(args.manifest)
        pairs, stats = build_general_trial(
            rows, dataset_id=args.dataset_id, split=args.split, seed=args.seed
        )
        report = json.dumps(stats, ensure_ascii=False, indent=2)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        with (args.output_dir / "trial_general.txt").open("x", encoding="utf-8", newline="\n") as target:
            target.writelines(" ".join(pair) + "\n" for pair in pairs)
        with (args.output_dir / "trial_general.tsv").open(
            "x", encoding="utf-8-sig", newline=""
        ) as target:
            writer = csv.writer(target, delimiter="\t")
            writer.writerow(("utt1", "utt2", "speaker_label", "segment_relation"))
            writer.writerows(pairs)
        with (args.output_dir / "trial_statistics.json").open("x", encoding="utf-8") as target:
            target.write(report + "\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"错误: {error}\n")

    print(report)


if __name__ == "__main__":
    main()
