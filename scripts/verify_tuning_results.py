"""Recompute the tuning tables (speedups.csv, quality.csv) from the archived paired runs."""
import csv
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.report_results import quality_rows, timing_rows


def verify(filename, expected):
    path = REPO / 'results' / 'dashboard' / filename
    with path.open(encoding='utf-8', newline='') as source:
        reader = csv.DictReader(source)
        rows = list(reader)
    if reader.fieldnames != list(expected[0]) or len(rows) != len(expected):
        raise ValueError(f'{path.name} has different columns or a different number of rows')
    for row_number, (stored, computed) in enumerate(zip(rows, expected), start=2):
        for field, value in computed.items():
            if isinstance(value, float):
                matches = math.isclose(float(stored[field]), value, rel_tol=1e-12, abs_tol=1e-12)
            else:
                matches = stored[field] == str(value)
            if not matches:
                raise ValueError(f'{path.name}:{row_number} {field}: stored {stored[field]}, recomputed {value}')
    print(f'{filename}: reproduced {len(rows)} rows')


if __name__ == '__main__':
    verify('speedups.csv', timing_rows())
    verify('quality.csv', quality_rows())
