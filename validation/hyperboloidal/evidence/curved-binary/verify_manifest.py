"""Read-only integrity check for the compact evidence package."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'manifest.json').read_text())
errors = []
for name, entry in manifest['files'].items():
    path = root / name
    if not path.is_file():
        errors.append(f'missing: {name}')
        continue
    data = path.read_bytes()
    if len(data) != entry['bytes']:
        errors.append(f'size mismatch: {name}')
    if hashlib.sha256(data).hexdigest() != entry['sha256']:
        errors.append(f'hash mismatch: {name}')
for name, entry in manifest.get('omitted_identical_aliases', {}).items():
    target = root / entry['identical_to']
    if not target.is_file():
        errors.append(f'missing alias target: {name}')
    elif hashlib.sha256(target.read_bytes()).hexdigest() != entry['sha256']:
        errors.append(f'alias target hash mismatch: {name}')
if errors:
    raise SystemExit('\n'.join(errors))
print(f"Verified {len(manifest['files'])} files; "
      f"{sum(e['bytes'] for e in manifest['files'].values())} bytes. "
      "Integrity only: no binary physical qualification.")
