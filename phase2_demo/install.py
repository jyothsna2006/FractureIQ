"""Add this module to the existing checkout, without modifying any existing file."""
from pathlib import Path
import argparse,shutil,subprocess
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args();root=a.repo.resolve()
    remote=subprocess.check_output(['git','-C',str(root),'remote','get-url','origin'],text=True).strip().lower()
    if remote.rstrip('/').removesuffix('.git') not in ('https://github.com/jyothsna2006/fractureiq','git@github.com:jyothsna2006/fractureiq','ssh://git@github.com/jyothsna2006/fractureiq'):
        raise SystemExit('Wrong repository remote; no changes made: '+remote)
    if not (root/'fractureiq/app.py').is_file():raise SystemExit('Existing FractureIQ app not found')
    dst=root/'phase2_demo'
    if dst.exists():raise SystemExit('Destination already exists; compare manually, no overwrite.')
    print('Repository:',root,'\nCommit:',subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),'\nTarget:',dst)
    if a.check:return
    shutil.copytree(HERE,dst,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.zip'))
    print('Added standalone module. Existing files/weights untouched. Run: python phase2_demo/serve.py')
if __name__=='__main__':main()
