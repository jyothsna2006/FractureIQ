"""Render held-out wrist pilot examples and prediction overlays."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
import torch

from .data import read_manifest, gray8, open_xray, transform
from .model import FractureModel


def compare(manifest, checkpoint, out, limit):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = FractureModel(variant=state.get("variant","legacy"))
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    candidates = {label: [] for label in (0,1)}
    for row in read_manifest(manifest):
        label = row["label"]
        if row["split"] == "test" and label in candidates and len(candidates[label]) < limit:
            candidates[label].append(row)
    height, width = 180, 180
    sheet = Image.new("RGB", (3*width,30+height*sum(map(len,candidates.values()))), "#0f1724")
    draw = ImageDraw.Draw(sheet)
    for i, title in enumerate(["Original", "Ground truth", "Pilot prediction"]):
        draw.text((width*i+8,8),title,fill="white")
    for index,row in enumerate(candidates[0]+candidates[1]):
        with open_xray(row["image"]) as original:
            image = gray8(original)
        tensor, (x,y,nw,nh,_,_) = transform(image,state["size"])
        with torch.inference_mode():
            prediction = model(tensor[None])
        score = float(prediction["cls"].sigmoid()[0])
        thumb = ImageOps.contain(image,(width-8,height-24)).convert("RGB")
        top = 30+height*index
        for panel in range(3):
            tile = thumb.copy()
            canvas = ImageDraw.Draw(tile)
            if panel == 1:
                boxes = row.get("boxes") or []
            elif panel == 2:
                size = state["size"]
                boxes = [[max(0,min(1,(a*size-x)/nw)),max(0,min(1,(b*size-y)/nh)),
                          max(0,min(1,(c*size-x)/nw)),max(0,min(1,(d*size-y)/nh))]
                         for confidence,(a,b,c,d) in zip(prediction["obj"][0].sigmoid().tolist(),prediction["boxes"][0].tolist())
                         if confidence >= .5]
            else:
                boxes = []
            for x1,y1,x2,y2 in boxes:
                canvas.rectangle((x1*tile.width,y1*tile.height,x2*tile.width,y2*tile.height),outline="#34e9cc",width=2)
            sheet.paste(tile,(panel*width+(width-tile.width)//2,top))
        draw.text((width+8,top+height-20),f"Fracture label {row['label']}",fill="white")
        draw.text((2*width+8,top+height-20),f"Model score {score:.3f}",fill="white")
    sheet.save(out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--per-label",type=int,default=4)
    args = parser.parse_args()
    compare(args.manifest,args.checkpoint,args.output,args.per_label)
