"""Import the pinned, repository-local 3D-Speaker dependency."""

import sys
from pathlib import Path


def use_speakerlab() -> None:
    """Give the vendored package precedence over environment installations."""
    root = Path(__file__).resolve().parents[1] / "third_party" / "3D-Speaker"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
