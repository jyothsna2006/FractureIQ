"""Verify authorized local checkpoint archive members, without loading model code."""
import argparse,hashlib,json,zipfile
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('research_root',type=Path);a=p.parse_args()
    spec=json.loads((Path(__file__).resolve().parents[1]/'reports/model_assets.json').read_text())
    refs=list(spec['selected_segmentation'].values())+[{'archive':spec['wrist_checkpoint_archive'],'member':spec['wrist_joint_member'],'sha256':spec['wrist_joint_sha256']}]
    for ref in refs:
        path=a.research_root/ref['archive']
        with zipfile.ZipFile(path) as z,z.open(ref['member']) as f:
            got=hashlib.file_digest(f,'sha256').hexdigest()
        if got!=ref['sha256']:raise SystemExit('Hash mismatch: '+ref['member'])
        print('Verified',ref['member'])
if __name__=='__main__':main()
