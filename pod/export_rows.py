"""A run's results in a few kilobytes, small enough to read out of a pod over a command line.

    python3 pod/export_rows.py METRICS.json > rows.txt

METRICS.json is one seed's metrics.json, or the metrics_mean_std.json that `python -m ladder.report`
writes for several. The output is a block per test, in the tests and the order the dashboard uses:

    # test name|unit
    learner mean std

std is left out for a single seed. A unit of "error" stands for the rung's own unit of error.
dashboard/build_data.py reads the file back.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard"))
from build_data import pair, tests_of  # noqa: E402

metrics = json.load(open(sys.argv[1]))
for test, unit, table in tests_of(metrics, "error"):
    lines = []
    for learner, value in table.items():
        mean, std = pair(value)
        if mean is not None:
            lines.append(f"{learner} {mean:.7g}" + ("" if std is None else f" {std:.5g}"))
    if lines:
        print(f"# {test}|{unit}")
        print("\n".join(lines))
