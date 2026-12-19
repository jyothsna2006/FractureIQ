"""Recompute fixed candidates after excluding flagged development pairs without reselection."""
import argparse
from pathlib import Path

from run_study import gate, load_json, summarize, write_json
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    path = parser.parse_args().directory
    report = load_json(path/'results.json')
    rows = [json.loads(line) for line in (path/'cases.jsonl').read_text().splitlines()]
    associated = {alias for pair in report['identity']['flagged_pairs'] if pair[3] for alias in pair[:2]}
    results = {}
    for split in ('calibration','review'):
        part = [r for r in rows if r['split']==split and r['case'] not in associated]
        baseline = summarize(part,'fused')
        results[split] = {'baseline':baseline}
        for family, candidate in report['selection'].items():
            key = candidate['selected']
            if key:
                score = summarize(part,key)
                results[split][key] = {'metrics':score,'gate_failures':gate(score,baseline,part,key,individual=split=='review')}
    write_json(path/'flagged-pair-sensitivity.json',{
        'scope':'Post hoc exclusion of cross-partition dHash flags. Fixed original candidates; no reselection.',
        'excluded_report_aliases':sorted(associated),'results':results})


if __name__ == '__main__':
    main()
