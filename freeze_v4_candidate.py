"""Freeze V4 candidate and its exact dependencies; final selection conditional on last pilot."""
from pathlib import Path
import json,zipfile,hashlib,io,torch
r=Path(__file__).resolve().parent
out=r/'regional_results'/'segmentation_roi_v4'
pilot=r/'segmentation_data_expansion'/'final_anatomy_crop.json'
receipt=out/'fallback_selection.json'
def digest(b):return hashlib.sha256(b).hexdigest()
def member(folder,archive,name):
    paths=list(folder.rglob(archive));assert len(paths)==1,(archive,paths)
    with zipfile.ZipFile(paths[0]) as z:
        b=z.read(name)
    ck=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
    return ck,{'archive':str(paths[0].relative_to(r)),'member':name,'sha256':digest(b),'epoch_zero_based':ck['epoch']}
def run():
    base=r/'regional_results'
    roi,roi_ref=member(out,'segmentation-roi-v4-checkpoints.zip','best.pt')
    det,det_ref=member(out,'segmentation-roi-v4-checkpoints.zip','proposal_detector.pt')
    glob,glob_ref=member(base/'segmentation','segmentation-development-checkpoints.zip','best.pt')
    tile,tile_ref=member(base/'segmentation_tiles','segmentation-tiles-development-checkpoints.zip','best.pt')
    assert roi['epoch']==14 and det['epoch']==11 and glob['epoch']==16 and tile['epoch']==10
    assert roi['fusion_weight']==.65 and roi['threshold']==.5
    assert glob_ref['sha256']=='5f740d9dff49dc9b8aa70d6fcc82414561b5dccab7404ee21276e2806fe16469'
    best=roi['history'][-1];assert best['epoch']==15
    assert .456<best['v4_fused_dice']<.458
    p=json.loads(pilot.read_text()) if pilot.exists() else {}
    rejected=p.get('status')=='completed' and p.get('passed') is False
    notebook=list((r/'kaggle_seg_roi_v4').glob('*.ipynb'));assert len(notebook)==1
    result={'status':'frozen_primary_candidate' if rejected else 'verified_fallback_pending_final_pilot','candidate':'V4','development_only':True,'clinical_release':False,'publisher_test_evaluated':False,'last_pilot_status':p.get('status'),'last_pilot_decision':p.get('decision'),'checkpoint_members':{'roi':roi_ref,'proposal_detector':det_ref,'global':glob_ref,'tile':tile_ref},'development_metrics':best,'inference':{'native_size':1536,'eval_size':768,'crop_size':512,'roi_weight':.65,'threshold':.5,'proposal_top_k':3,'nms_iou':.4,'global_tile_weight':.5,'notebook':str(notebook[0].relative_to(r)),'notebook_sha256':digest(notebook[0].read_bytes())},'limitations':['mixed anatomy development cohort','poor proposal recall; no clinical qualification','positive-only validation, negative false positives need independent assessment','publisher test must remain frozen until separate predeclared evaluation','candidate selection not proof of generalization']}
    receipt.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
run()
