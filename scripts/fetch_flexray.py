"""Local setup: verified optional external asset, no third-party weight redistribution."""
import argparse,hashlib,json,shutil,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser(description='FleXray is CC-BY-NC-4.0; read the original terms before use.')
    p.add_argument('--accept-research-terms',action='store_true')
    p.add_argument('--from-file',type=Path,help='Copy an already authorized local ONNX model')
    a=p.parse_args()
    if not a.accept_research_terms:p.error('Review original model terms and explicitly accept research-use restrictions.')
    m=json.loads((ROOT/'models/manifest.json').read_text())['flexray'];dst=ROOT/m['local_relative_path'];dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.is_file() and digest(dst)==m['sha256']:print('Verified existing FleXray asset');return
    tmp=dst.with_suffix('.download')
    try:
        if a.from_file:
            if digest(a.from_file)!=m['sha256']:raise RuntimeError('Source checksum mismatch')
            shutil.copyfile(a.from_file,tmp)
        else:
            url=f"https://huggingface.co/{m['repository']}/resolve/{m['revision']}/{m['remote_file']}"
            urllib.request.urlretrieve(url,tmp)
        if tmp.stat().st_size!=m['bytes'] or digest(tmp)!=m['sha256']:raise RuntimeError('FleXray checksum or size mismatch')
        tmp.replace(dst);print('Verified FleXray external asset')
    finally:
        if tmp.exists():tmp.unlink()
if __name__=='__main__':main()
