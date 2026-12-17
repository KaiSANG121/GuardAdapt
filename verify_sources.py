"""Validate the snapshot offline. No robot, ML imports, or data access."""
from pathlib import Path
import hashlib
import ast

ROOT = Path(__file__).resolve().parent
for manifest in sorted((ROOT/'provenance').glob('*.sha256')):
    rows = manifest.read_text().splitlines()
    if not rows:
        raise ValueError(manifest)
    for line in rows:
        expected, name = line.split('  ', 1)
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
            raise ValueError(name)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(name)
        if path.suffix == '.py':
            ast.parse(data, filename=name)
    print(f'{manifest.name}: {len(rows)} OK')
