"""Archive raw samples with the successful independent cache validation."""

import gzip
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = [*sorted((root / "raw").glob("calibration_*.json")), root / "validation.json"]
assert len(files) == 19
with gzip.open(root / "cold6.jsonl.gz", "wt") as f:
    for file in files:
        record = json.loads(file.read_text())
        assert not record["stamp"]["dirty"]
        print(json.dumps(record, separators=(",", ":")), file=f)
