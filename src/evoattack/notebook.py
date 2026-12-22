"""Read the printed results stored in the original course notebook (read-only)."""

import json
import re
from pathlib import Path


def saved_results(path: Path) -> dict:
    """{(run, target, quantity): value} parsed from the notebook's saved text output."""
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    text = "".join(
        "".join(out.get("text", ""))
        for cell in notebook["cells"]
        for out in cell.get("outputs", [])
    )
    found = {}
    ga_line = r"^(.+?)\s+GA success rate =\s*([\d.]+) \| mean queries/img =\s*([\d.]+)"
    for name, asr, queries in re.findall(ga_line, text, flags=re.M):
        found[("GA", name.strip(), "asr")] = float(asr)
        found[("GA", name.strip(), "mean_queries")] = float(queries)
    target = None
    for line in text.splitlines():
        header = re.match(r"=== (.+?) === evolution time", line)
        if header:
            target = header.group(1)
            continue
        fields = line.split()
        # seed, train fitness, train ASR, test ASR, size, depth, chosen
        if target and len(fields) == 7 and fields[0].isdigit() and fields[6] in ("True", "False"):
            run = f"GP seed {fields[0]}"
            for quantity, value in zip(("train_asr", "test_asr", "size", "depth"), fields[2:6]):
                found[(run, target, quantity)] = float(value)
    return found
