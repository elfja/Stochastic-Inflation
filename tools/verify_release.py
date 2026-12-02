#!/usr/bin/env python3
"""Check the files listed in the distributed SHA256SUMS.txt (standard library only)."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = root / 'SHA256SUMS.txt'
failures = []
count = 0
for row in manifest.read_text(encoding='utf-8').splitlines():
    if not row.strip():
        continue
    expected, relative = row.split('  ', 1)
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        failures.append(relative + ': missing or invalid path')
    elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        failures.append(relative + ': SHA256 differs')
    count += 1
if failures:
    raise SystemExit('\n'.join(failures))
print('Verified', count, 'distributed files. Additional local files are not checked.')
