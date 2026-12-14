"""Generate a manifest from the official 3D-Speaker indices."""

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Support direct execution by absolute path from any working directory.
    sys.path.insert(0, str(Path(__file__).parents[2]))

from dataset.adapters.prepare_3dspeaker import build_manifest
from dataset.manifest import CSV_ENCODING, FIELDS, summarize_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 3D-Speaker 九列 Manifest")
    parser.add_argument("--wav-scp", type=Path, required=True)
    parser.add_argument("--utt2spk", type=Path, required=True)
    parser.add_argument("--utt2info", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--split", required=True, help="原始数据实际所属的切分")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="显式允许覆盖现有输出文件")
    args = parser.parse_args()

    try:
        if not args.overwrite and (args.output.exists() or args.output.is_symlink()):
            raise FileExistsError(f"输出已存在: {args.output}，覆盖需要 --overwrite")
        rows = build_manifest(
            args.wav_scp, args.utt2spk, args.utt2info, args.audio_root, args.split
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w" if args.overwrite else "x", encoding=CSV_ENCODING, newline="") as target:
            writer = csv.DictWriter(target, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, csv.Error, RuntimeError) as error:
        parser.exit(1, f"错误: {error}\n")

    print(json.dumps({"output": str(args.output), **summarize_manifest(rows)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
