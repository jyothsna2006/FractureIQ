"""Generate comprehensive candidate comparison tables from the raw study report."""
import argparse
import json
from pathlib import Path


def percent(value):
    return '—' if value is None else f'{100*value:.1f}%'


def table(metrics):
    lines = [
        '| Candidate | Dice | IoU | Pixel precision | Pixel recall | Negative any | Negative area ≥0.1% | Lesion sensitivity IoU .10 | Lesion sensitivity IoU .25 | Positive zero-overlap rate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name,m in metrics.items():
        fields = ['dice','iou','precision','recall','negative_any','negative_area_event','lesion_10','lesion_25','miss']
        lines.append('| ' + ' | '.join([name,*(percent(m[key]) for key in fields)]) + ' |')
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    out=parser.parse_args().directory
    d=json.loads((out/'results.json').read_text())
    blocks=['# Candidate comparison', 'Percentages use the frozen 512 reference grid. Global, tiled, their average, and ROI-only rows are ablations. They were excluded from postprocessing selection. Review data was previously used for development.']
    for key,title in [('calibration','Calibration'),('review','Disjoint review'),('development','All development'),('small_positive','Small-annotation proxy'),('hand_scope','Hand-only scope')]:
        m=d['metrics'][key]
        first=m['fused']
        blocks += [f'## {title}',f"{first['n_positive']} positive views, {first['n_negative']} negative views, {first['n_lesions']} annotated lesions.",table(m)]
    blocks.extend(['## Prospective gates', 'Each family selected from calibration only. “None” means the whole family failed the calibration gate.'])
    for family,trial in d['selection'].items():
        blocks.append(f"- **{family}** — {trial['selected'] or 'None'}. Review failures: {', '.join(trial.get('review_failures', ())) or ('none' if trial['selected'] else 'review gate not applicable')}.")
    (out/'candidate-comparisons.md').write_text('\n\n'.join(blocks)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
