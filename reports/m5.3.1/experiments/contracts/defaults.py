"""Generate both production boundaries with the installed compiler."""

import sys
from pathlib import Path

from typed.lower import snapshot


def defaults(root: Path) -> None:
    for w in ("W1", "W5", "W2", "W3", "W4"):
        for mode in ("external", "internal"):
            print(w, mode, flush=True)
            snapshot(root / f"{w}-{mode}", w, mode)


if __name__ == "__main__":
    defaults(Path(sys.argv[1]))
