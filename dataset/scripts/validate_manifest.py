"""Validate the shared manifest format and report data completeness."""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Support direct execution by absolute path from any working directory.
    sys.path.insert(0, str(Path(__file__).parents[2]))

from dataset.manifest import read_manifest, summarize_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="校验九列 Manifest")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--audio-root", type=Path, help="检查解析后的路径是否仍在此目录内")
    parser.add_argument("--check-audio", action="store_true", help="检查音频文件存在性，需提供 --audio-root")
    args = parser.parse_args()

    try:
        rows = read_manifest(args.manifest, audio_root=args.audio_root, check_audio=args.check_audio)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"错误: {error}\n")
    summary = summarize_manifest(rows)
    print(json.dumps({
        "valid": True,
        "checked_audio_exists": args.check_audio,
        "checked_resolved_containment": args.audio_root is not None,
        **summary,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
