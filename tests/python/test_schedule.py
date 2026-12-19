import re
from pathlib import Path

from jacquard.schedule import schema


def test_schedule_fields():
    document = (Path(__file__).resolve().parents[2] / "docs/schedule.md").read_text()
    fields = re.findall(r"^\| `((?:runtime|compile)\.[^`]+)`", document, flags=re.M)
    compiled = schema()
    assert compiled["schema"] == 2
    assert sorted(fields) == sorted(compiled["fields"])
    assert len(set(fields)) == len(fields)
