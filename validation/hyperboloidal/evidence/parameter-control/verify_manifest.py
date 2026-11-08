"""Verify the sealed coordinate-spin evidence, without numerical work."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
manifest=json.loads((root/'manifest.json').read_text())
for name,row in manifest['files'].items():
    data=(root/name).read_bytes()
    assert len(data)==row['bytes'],name
    assert hashlib.sha256(data).hexdigest()==row['sha256'],name
print(f"Verified {len(manifest['files'])} evidence files")
