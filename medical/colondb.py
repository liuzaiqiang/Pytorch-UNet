"""ColonDB U-Net: single-output binary segmentation, research comparison baseline."""
import argparse
import csv
import json
import logging
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from medical.colondb_data import PROJECT_ROOT, resolve_dataset, split_manifest, load_pair, preprocess, manifest_sha256, binary_metrics
from unet import UNet


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train","val","test","check"))
    for name in ("data-root","dataset-root","train-path","val-path","test-path"):
        p.add_argument("--"+name)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output-root",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--seed",type=int,default=2222)
    p.add_argument("--img-size",type=int)
    p.add_argument("--bilinear",type=int,choices=(0,1))
    for name,v in (("batch-size",4),("test-batch-size",1),("epochs",200),("num-workers",0),
                   ("top-n",5),("max-train-batches",2),("max-test-cases",1)):
        p.add_argument("--"+name,type=int,default=v)
    for name,v in (("lr",1e-4),("weight-decay",1e-4),("clip",.5),("top-n-threshold",75.),("eta-min",1e-6),("threshold",.5)):
        p.add_argument("--"+name,type=float,default=v)
    for name,v in (("amp",0),("augmentation",1),("multiscale",1),("top-n-enabled",1),
                   ("save-last",1),("save-png",1),("save-reference",1),("save-probability",0),("smoke",0)):
        p.add_argument("--"+name,type=int,choices=(0,1),default=v)
    p.add_argument("--scheduler",choices=("constant","cosine"),default="constant")
    return p


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


class TrainPairs(Dataset):
    def __init__(self, pairs, size, augmentation):
        self.pairs,self.size,self.augmentation=pairs,size,augmentation
    def __len__(self): return len(self.pairs)
    def __getitem__(self,index):
        x,y=preprocess(*load_pair(self.pairs[index]),self.size,self.augmentation)
        return torch.from_numpy(x),torch.from_numpy(y)


def structure_loss(logits, mask):
    logits=logits.float(); mask=mask.float()
    weight=1+5*(F.avg_pool2d(mask,31,stride=1,padding=15)-mask).abs()
    bce=(F.binary_cross_entropy_with_logits(logits,mask,reduction="none")*weight).sum((2,3))/weight.sum((2,3))
    prob=logits.sigmoid()
    inter=(prob*mask*weight).sum((2,3))
    union=((prob+mask)*weight).sum((2,3))
    return (bce+1-(inter+1)/(union-inter+1)).mean()


def write_json(path, obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")


def save_weight(model,path):
    tmp=path.with_suffix(".tmp")
    torch.save(model.state_dict(),tmp)
    tmp.replace(path)


def csv_rows(path,rows,append=False):
    with path.open("a" if append else "w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        if f.tell()==0: writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def evaluate(model,pairs,a,device,out=None):
    model.eval()
    rows=[]
    if a.smoke: pairs=pairs[:a.max_test_cases]
    # Batches have uniform input size; predictions are restored to each native mask grid.
    for start in range(0,len(pairs),a.test_batch_size):
        batch=pairs[start:start+a.test_batch_size]
        native=[load_pair(pair) for pair in batch]
        x=np.stack([preprocess(im,gt,a.img_size)[0] for im,gt in native])
        logits=model(torch.from_numpy(x).to(device))
        if not torch.isfinite(logits).all(): raise FloatingPointError("Nonfinite evaluation logits")
        for i,((im,mask),(image_path,_)) in enumerate(zip(native,batch)):
            gt=np.asarray(mask)>0
            prob=F.interpolate(logits[i:i+1].float(),size=gt.shape,mode="bilinear",align_corners=False).sigmoid()[0,0].cpu().numpy()
            prob=(prob-prob.min())/(prob.max()-prob.min()+1e-8)
            pred=prob>=a.threshold
            name=image_path.stem+".png"
            row=dict(case_name=name,**binary_metrics(pred,gt))
            rows.append(row)
            if out and a.save_png:
                folder=out/"predictions"; folder.mkdir(exist_ok=True)
                Image.fromarray(pred.astype(np.uint8)*255).save(folder/name)
            if out and a.save_reference:
                for sub, picture in (("images",im),("ground_truth",mask)):
                    folder=out/sub; folder.mkdir(exist_ok=True)
                    picture.save(folder/name)
            if out and a.save_probability:
                folder=out/"probabilities"; folder.mkdir(exist_ok=True)
                Image.fromarray(np.clip(prob*255,0,255).astype(np.uint8)).save(folder/name)
    summary=dict(images=len(rows),dice=float(np.mean([r["dice"] for r in rows])),iou=float(np.mean([r["iou"] for r in rows])))
    if out:
        mean_row=dict(case_name="MEAN",dice=summary["dice"],iou=summary["iou"],
                      **{k:sum(r[k] for r in rows) for k in ("TP","TN","FP","FN")})
        std_row=dict(case_name="STD",dice=float(np.std([r["dice"] for r in rows])),
                     iou=float(np.std([r["iou"] for r in rows])),TP="",TN="",FP="",FN="")
        csv_rows(out/"test_metrics.csv",rows+[mean_row,std_row])
        write_json(out/"metrics.json",dict(**summary,threshold=a.threshold,
                    manifest_sha256=manifest_sha256(pairs),smoke=bool(a.smoke)))
    return summary


def train(a,model,pairs,device,out):
    loader=DataLoader(TrainPairs(pairs["train"],a.img_size,a.augmentation),batch_size=a.batch_size,shuffle=True,
                      num_workers=a.num_workers,pin_memory=device.type=="cuda",generator=torch.Generator().manual_seed(a.seed))
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=a.eta_min) if a.scheduler=="cosine" else None
    scaler=torch.cuda.amp.GradScaler(enabled=bool(a.amp))
    board=[];best=-1.
    for epoch in range(1,(1 if a.smoke else a.epochs)+1):
        model.train()
        loss_sum=0.;updates=0
        for step,(images,masks) in enumerate(loader):
            images,masks=images.to(device),masks.to(device)
            for rate in ((.75,1.,1.25) if a.multiscale else (1.,)):
                if rate!=1:
                    size=max(32,int(round(a.img_size*rate/32)*32))
                    x=F.interpolate(images,size=(size,size),mode="bilinear",align_corners=True)
                    y=F.interpolate(masks,size=(size,size),mode="nearest")
                else: x,y=images,masks
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type,enabled=bool(a.amp)):
                    loss=structure_loss(model(x),y)
                if not torch.isfinite(loss): raise FloatingPointError("Nonfinite train loss")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_value_(model.parameters(),a.clip)
                scaler.step(opt);scaler.update()
                loss_sum+=float(loss.detach());updates+=1
            if a.smoke and step+1>=a.max_train_batches: break
        score=evaluate(model,pairs["val"],a,device)
        row=dict(epoch=epoch,loss=loss_sum/updates,lr=opt.param_groups[0]["lr"],val_dice=score["dice"],val_iou=score["iou"])
        csv_rows(out/"epoch_metrics.csv",[row],append=True)
        logging.info("EPOCH %s",row)
        if a.smoke:
            save_weight(model,out/"SMOKE_epoch_001.pth")
            break
        if score["dice"]>best:
            best=score["dice"]
            save_weight(model,out/"best.pth")
            write_json(out/"best_metrics.json",dict(epoch=epoch,**score))
        if a.top_n_enabled and score["dice"]*100>=a.top_n_threshold and (len(board)<a.top_n or score["dice"]>board[-1]["dice"]):
            name=f"epoch_{epoch:03d}_dice_{score['dice']*100:.2f}_iou_{score['iou']*100:.2f}.pth"
            save_weight(model,out/name)
            board=sorted(board+[dict(epoch=epoch,checkpoint=name,**score)],key=lambda item:(-item["dice"],item["epoch"]))
            for item in board[a.top_n:]: (out/item["checkpoint"]).unlink()
            board=board[:a.top_n]
            write_json(out/"topn_manifest.json",board)
        if epoch==a.epochs and a.save_last: save_weight(model,out/"last.pth")
        if scheduler: scheduler.step()
    logging.info("TRAIN_FINISHED %s",out)


def main():
    a=parser().parse_args()
    cfg={}
    if a.mode in ("val","test"):
        if not a.checkpoint or not a.checkpoint.is_file(): raise FileNotFoundError("Specify existing --checkpoint")
        a.checkpoint=a.checkpoint.resolve()
        config=a.checkpoint.parent/"config.json"
        if config.is_file():
            cfg=json.loads(config.read_text(encoding="utf-8"))
            if cfg.get("dataset")!="ColonDB": raise ValueError("Not a ColonDB checkpoint config")
            if cfg.get("smoke") and not a.smoke: raise ValueError("Use SMOKE_TEST=1 for smoke checkpoint")
            if not a.data_root and not a.dataset_root:
                a.dataset_root=cfg.get("dataset_root")
                for split in ("train","val","test"):
                    key=split+"_path"
                    if not getattr(a,key): setattr(a,key,cfg["split_paths"].get(split))
            if a.bilinear is not None and a.bilinear!=cfg["bilinear"]: raise ValueError("BILINEAR conflicts with checkpoint config")
            if a.img_size is not None and a.img_size!=cfg["img_size"]: raise ValueError("IMG_SIZE conflicts with checkpoint config")
    a.img_size=a.img_size if a.img_size is not None else cfg.get("img_size",352)
    a.bilinear=a.bilinear if a.bilinear is not None else cfg.get("bilinear",0)
    if (a.img_size<32 or a.num_workers<0 or min(a.batch_size,a.test_batch_size,a.epochs,a.top_n,a.max_train_batches,a.max_test_cases)<1
        or not all(math.isfinite(v) for v in (a.lr,a.weight_decay,a.clip,a.top_n_threshold,a.eta_min,a.threshold))
        or a.lr<=0 or a.weight_decay<0 or a.clip<=0 or not 0<=a.top_n_threshold<=100 or not 0<=a.eta_min<=a.lr or not 0<a.threshold<1):
        raise ValueError("Invalid training settings")
    splits=("train","val","test") if a.mode in ("check","train") else (a.mode,)
    overrides={split:getattr(a,split+"_path") for split in ("train","val","test")}
    root=resolve_dataset(a.data_root,a.dataset_root) if not all(overrides[s] for s in splits) else Path(a.dataset_root or Path(overrides[splits[0]]).parent).resolve()
    paths,pairs=split_manifest(root,overrides,splits)
    hashes={s:manifest_sha256(v) for s,v in pairs.items()}
    if a.mode in ("val","test") and cfg.get("manifest_sha256",{}).get(a.mode) not in (None,hashes[a.mode]):
        raise ValueError("Evaluation split file manifest differs from training config")
    print("SPLITS", {s:len(v) for s,v in pairs.items()},"MANIFEST_SHA256",hashes,flush=True)
    if a.mode=="check":
        for split in splits:
            for pair in pairs[split]: load_pair(pair)
        return
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if a.amp and a.mode=="train" and device.type!="cuda": raise ValueError("AMP requires CUDA")
    seed_all(a.seed)
    stamp=("SMOKE_" if a.smoke else "")+datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if a.mode=="train":
        out=(a.output_root or PROJECT_ROOT/"model_pth")/"ColonDB"/"UNet"/f"seed_{a.seed}"/stamp
    else:
        out=(a.output_root or a.checkpoint.parent)/(a.mode+"_colondb_"+stamp)
    out.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",handlers=[logging.StreamHandler(),logging.FileHandler(out/"run.log")])
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(dataset="ColonDB",dataset_root=str(root),split_paths=paths,manifest_sha256=hashes,model="milesial-UNet",input_channels=3,num_classes=1,optimizer="AdamW",selection_split="val",pretrained=False)
    write_json(out/"config.json",config);logging.info("CONFIG %s",config)
    model=UNet(3,1,bilinear=bool(a.bilinear)).to(device)
    if a.mode=="train": train(a,model,pairs,device,out)
    else:
        model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True),strict=True)
        logging.info("FILE_LOAD_SUCCESS %s",a.checkpoint)
        score=evaluate(model,pairs[a.mode],a,device,out)
        logging.info("%s_FINISHED %s %s",a.mode.upper(),score,out)


if __name__=="__main__": main()
