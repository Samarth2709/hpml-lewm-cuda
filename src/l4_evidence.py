"""Read the L4 measurements using the original paths in the report tables."""
import json
from pathlib import Path
from zipfile import ZipFile

FOLDER = Path('results/independent_2026_12_11')


def read_l4(repo, path):
    with ZipFile(repo / FOLDER / 'measurements.zip') as archive:
        return json.loads(archive.read(Path(path).as_posix()))
