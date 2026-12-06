"""Correct official FleXray ONNX probability handling; keep original failed receipt."""
from pathlib import Path
p=Path(__file__).with_name('run_flexray_anatomy_pilot.py')
s=p.read_text(encoding='utf-8')
s=s.replace("'flexray_anatomy_pilot.tmp'","'flexray_anatomy_corrected.tmp'").replace("'flexray_anatomy_pilot.json'","'flexray_anatomy_corrected.json'")
old="""            # The official bundle output is raw logits; apply independent sigmoid.
            probs=1/(1+np.exp(-np.clip(pred[0],-40,40)))"""
new="""            # Official README: ONNX export has sigmoid baked in.
            assert float(pred.min())>=-1e-4 and float(pred.max())<=1.0001, (pred.min(),pred.max())
            probs=np.clip(pred[0],0,1)
            report.setdefault('probability_ranges',[]).append({'source_image':name,'min':float(pred.min()),'max':float(pred.max()),'mean':float(pred.mean())})"""
assert old in s
s=s.replace(old,new)
s=s.replace("results.append({'source_image':name","assert all(v<65536 for v in counts.values()), 'saturated anatomical channel'\n            results.append({'source_image':name")
s=s.replace("decision='technical feasibility only; require bone annotation benchmark before measurements'","decision='corrected ONNX probabilities; technical feasibility only; require bone annotation benchmark before measurements'")
exec(compile(s,str(p),'exec'))
