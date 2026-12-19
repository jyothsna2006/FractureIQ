"""Fresh frozen stage score histograms over valid pixels, with no image export."""
import argparse
import io
from pathlib import Path
from time import perf_counter
import zipfile

import numpy as np
from PIL import Image
import torch

from fractureiq.inference import Engine
from run_study import Instrumented, gray_reference, load_json, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    h=args.research/'segmentation_research_20261206'
    protocol=load_json(h/'resolution_768/protocol.json')
    cases=[(n,True) for n in protocol['development_ids']]+[(n,False) for n in protocol['negative_development_ids']]
    excluded=set(protocol['protected_local_ids']+protocol['excluded_publisher_test_ids'])
    edges=np.linspace(0,1,21)
    counts={}
    per_case=[]
    torch.set_num_threads(3)
    engine=Engine(device='cuda')
    net=Instrumented(engine)
    started=perf_counter()
    with zipfile.ZipFile(args.research/'fracatlas_audit/FracAtlas.zip') as archive:
        for i,(name,positive) in enumerate(cases):
            assert name not in excluded
            directory='Fractured' if positive else 'Non_fractured'
            with Image.open(io.BytesIO(archive.read(f'FracAtlas/images/{directory}/{name}'))) as image:
                im=image.convert('L')
            maps,*_=net.run(im,[])
            _,valid=gray_reference(im)
            full={stage:np.histogram(values[valid],edges)[0] for stage,values in maps.items() if stage!='roi_support'}
            roi = valid & (maps['roi_support']>=.5)
            full['roi_covered_pixels_only'] = np.histogram(maps['roi_only'][roi],edges)[0]
            category='positive' if positive else 'negative'
            group=counts.setdefault(category,{stage:np.zeros(20,dtype=np.int64) for stage in full})
            for stage,histogram in full.items():
                group[stage]+=histogram
            per_case.append({'case':f'V4-{i+1:03d}','positive':positive,
                             'histograms':{stage:histogram.tolist() for stage,histogram in full.items()}})
    elapsed=perf_counter()-started
    write_json(args.output/'stage-histograms.json',{
        'scope':'Independent repeat GPU inference, same development images; raw bin counts on valid 512-grid pixels.',
        'bins':edges.tolist(),'bin_convention':'Lower inclusive and upper exclusive, except final bin includes 1.0.',
        'elapsed_s':elapsed,'gpu':torch.cuda.get_device_name(),
        'counts':{group:{stage:histogram.tolist() for stage,histogram in record.items()} for group,record in counts.items()},
        'per_case':per_case})
    print(f'Histogram run: {len(per_case)} cases, {elapsed:.3f} s')


if __name__=='__main__':
    main()
