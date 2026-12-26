"""Collect the stamped native result records without copying model tensors."""

import gzip
import json
import sys
from pathlib import Path

folder, pattern, output = sys.argv[1:]
files = sorted(Path(folder).glob(pattern))
assert files
with gzip.open(output, "wt") as dst:
    for path in files:
        record = json.loads(path.read_text())
        assert not record["stamp"]["dirty"]
        print(json.dumps(record, separators=(",", ":")), file=dst)
print(output, len(files))
