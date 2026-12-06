import argparse,json
from pathlib import Path
from .data import read_manifest,audit
p=argparse.ArgumentParser(); p.add_argument('manifest'); p.add_argument('--out',default='audit.json'); a=p.parse_args(); r=audit(read_manifest(a.manifest)); Path(a.out).write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2)); raise SystemExit(1 if r['errors'] else 0)
