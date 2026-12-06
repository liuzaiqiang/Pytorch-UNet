"""Medical U-Net runner. Original UNet layers and Carvana entry points are untouched."""
import argparse
import csv
from datetime import datetime
import hashlib
import faulthandler
import json
import logging
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.nn import functional as F

from unet import UNet
from utils.dice_score import dice_loss
from medical.synapse import DEFAULT_DATA_ROOT, PROJECT_ROOT, ORGANS, SHORT, protocol, TrainSlices, volumes, resize
from research_diagnostics import (Report, Confidence, case_matrices, counts_from_matrix,
                                  pooled_author_metrics, write_csv, write_json)

def args_parser():
    p=argparse.ArgumentParser(description="U-Net Synapse 18/12")
    p.add_argument("mode",choices=("train","test","check"))
    p.add_argument("--data-root",default=None)
    p.add_argument("--train-path",default=None)
    p.add_argument("--volume-path",default=None)
    p.add_argument("--list-dir",default=None)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output-root",type=Path,default=PROJECT_ROOT/"model_pth")
    p.add_argument("--device",default="cuda")
    p.add_argument("--seed",type=int,default=2222)
    p.add_argument("--img-size",type=int,default=224)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--epochs",type=int,default=150)
    p.add_argument("--lr",type=float,default=1e-5)
    p.add_argument("--weight-decay",type=float,default=1e-8)
    p.add_argument("--momentum",type=float,default=.999)
    p.add_argument("--gradient-clipping",type=float,default=1.)
    p.add_argument("--num-workers",type=int,default=0)
    for key,default in (("bilinear",0),("amp",0),("top-n-enabled",1),("save-last",1),
                        ("smoke",0),("save-png",1),("save-probability",0)):
        p.add_argument("--"+key,type=int,choices=(0,1),default=default)
    p.add_argument("--top-n",type=int,default=5)
    p.add_argument("--top-n-threshold",type=float,default=75.)
    p.add_argument("--max-train-batches",type=int,default=2)
    p.add_argument("--max-test-cases",type=int,default=1)
    return p

def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def git_head():
    try:return subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT_ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):return None

def log_setup(out):
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(out/"run.log",encoding="utf-8")],force=True)

def model_for(config,device):
    return UNet(n_channels=1,n_classes=9,bilinear=bool(config["bilinear"])).to(device)

def loss_fn(logits,y):
    # Same multiclass CE + soft Dice and all-channel convention as upstream train.py.
    return F.cross_entropy(logits,y)+dice_loss(F.softmax(logits,dim=1).float(),
        F.one_hot(y,9).permute(0,3,1,2).float(),multiclass=True)

def describe_model(model,out,size,device):
    total=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    result=dict(params=total,trainable=trainable,frozen=total-trainable,input_shape=[1,1,size,size],
                dtype="float32",macs=None,profiler="THOP MACs; no multiplication by 2")
    # THOP modifies hooks/buffers: profile a disposable model, never the trained model.
    try:
        from thop import profile
        m=UNet(1,9,bilinear=model.bilinear).eval()
        with torch.no_grad():result["macs"]=float(profile(m,inputs=(torch.zeros(1,1,size,size),),verbose=False)[0])
        del m
    except Exception as exc:
        result["profiler_error"]=str(exc)
        logging.warning("MACs unavailable: %s",exc)
    write_json(out/"complexity.json",result)
    (out/"model.txt").write_text(str(model),encoding="utf-8")
    logging.info("MODEL %s device=%s",result,device)

def sync(device):
    if device.type=="cuda":torch.cuda.synchronize(device)

def legacy_dice(counts):
    tp,tn,fp,fn=counts
    # Preserve reference EMCAD convention, not a claim about the 2015 U-Net paper.
    return 1. if tp+fp and not tp+fn else 2.*tp/(2*tp+fp+fn) if tp+fp and tp+fn else 0.

def filename(epoch,summary,prefix=""):
    if summary["cases"]!=12 or len(summary["per_organ"])!=8:
        raise ValueError("Cannot name a formal checkpoint using incomplete evaluation")
    values=summary["per_organ"]
    if not np.isfinite(values).all():raise ValueError("Nonfinite checkpoint metrics")
    return prefix+f"epoch_{epoch:03d}_dice_{summary['dice']*100:.2f}_hd95_{summary['hd95']:.2f}_"+"_".join(
        f"{name}{row[0]*100:.2f}" for name,row in zip(SHORT,values))+".pth"

def save_weight(model,path):
    tmp=path.with_suffix(".tmp")
    torch.save(model.state_dict(),tmp)
    os.replace(tmp,path)
    logging.info("CHECKPOINT_SAVED %s",path)

def append_row(path,row):
    with path.open("a",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        if f.tell()==0:w.writeheader()
        w.writerow(row)

def render_png(image,labels,path):
    # Use the exact same palette construction and renderer as the pinned EMCAD branch.
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt,colors
    from segmentation_mask_overlay import overlay_masks
    palette=["red","darkorange","yellow","forestgreen","blue","purple","magenta","cyan"]
    cmap={k:colors.CSS4_COLORS[k] for k in sorted(colors.CSS4_COLORS) if k in palette}
    fig=overlay_masks(image,[labels==i for i in range(1,9)],labels=list(ORGANS),colors=cmap.copy(),mask_alpha=.5)
    try:fig.savefig(path,bbox_inches="tight",dpi=300)
    finally:plt.close(fig)

def save_case(out,name,image,gt,pred,save_png):
    from PIL import Image
    # Lossless original-grid volume, without invented physical metadata.
    case_dir=out/name
    case_dir.mkdir()
    np.savez_compressed(case_dir/"volume.npz",image=image,gt=gt,pred=pred)
    if save_png:
        for z in range(len(gt)):
            im=image[z]
            lo,hi=float(im.min()),float(im.max())
            gray=np.clip((im-lo)/(hi-lo if hi>lo else 1.)*255,0,255).astype(np.uint8)
            Image.fromarray(gray).save(case_dir/f"{name}_{z}_image.png")
            for key,mask in (("gt",gt[z]),("pred",pred[z])):
                Image.fromarray(mask).save(case_dir/f"{name}_{z}_{key}_mask.png")
                render_png(im,mask,case_dir/f"{name}_{z}_{key}.png")
            error=np.zeros(gt[z].shape+(3,),np.uint8)
            error[(gt[z]!=0)&(gt[z]==pred[z])]=(42,165,109)
            error[(pred[z]!=0)&(gt[z]!=pred[z])]=(255,164,35)
            error[(gt[z]!=0)&(pred[z]==0)]=(224,51,64)
            error[(gt[z]!=0)&(pred[z]!=0)&(gt[z]!=pred[z])]=(180,80,220)
            Image.fromarray(error).save(case_dir/f"{name}_{z}_error.png")
            Image.fromarray(np.where((pred[z]!=0)&(pred[z]!=gt[z]),255,0).astype(np.uint8)).save(case_dir/f"{name}_{z}_fp.png")
            Image.fromarray(np.where((gt[z]!=0)&(gt[z]!=pred[z]),255,0).astype(np.uint8)).save(case_dir/f"{name}_{z}_fn.png")
            if (z+1)%25==0:logging.info("PNG_PROGRESS %s %d/%d",name,z+1,len(gt))

@torch.no_grad()
def evaluate(model,manifest,config,device,full=False,out=None,limit=None,save_png=False,save_probability=False):
    was_training=model.training
    model.eval()
    records=[];case_values=[];case_rows=[]
    report=Report(out,"Synapse",["background"]+list(ORGANS)) if out else None
    start=time.perf_counter()
    try:
        for name,image,gt in volumes(manifest,limit):
            logging.info("CASE_START %s shape=%s",name,gt.shape) if full else None
            pred=np.empty(gt.shape,np.uint8)
            confidence=Confidence(9) if report else None
            fw=0.
            probability_dir=None
            if out and save_probability:
                probability_dir=out/"probabilities"/name
                probability_dir.mkdir(parents=True)
            for z,plane in enumerate(image):
                im=resize(plane,(config["img_size"],)*2,3)
                x=torch.from_numpy(np.ascontiguousarray(im,np.float32))[None,None].to(device)
                sync(device);tick=time.perf_counter()
                logits=model(x)
                sync(device);fw+=time.perf_counter()-tick
                if not torch.isfinite(logits).all():raise FloatingPointError("Nonfinite evaluation logits")
                pred[z]=resize(logits.argmax(1)[0].cpu().numpy().astype(np.uint8),plane.shape,0)
                if confidence is not None:
                    prob=logits.softmax(1)[0]
                    confidence.add(pred[z],gt[z],resize(prob.amax(0).cpu().numpy(),plane.shape,0))
                    if probability_dir:
                        # Native network grid with explicit shape; no huge 3-D probability buffer.
                        np.savez_compressed(probability_dir/f"{z:04d}.npz",probability=prob.cpu().numpy(),original_shape=plane.shape)
            matrices=case_matrices(pred,gt,9)
            vals=[];diag=[]
            for k,organ in enumerate(ORGANS,1):
                counts=counts_from_matrix(matrices[0],k)
                if full:
                    logging.info("METRIC_START %s %s",name,organ)
                    value,extra=pooled_author_metrics(pred==k,gt==k,counts)
                    diag.append(dict(dice=value[0],hd95=value[1],surface_diagnostics=extra))
                    records.append(dict(case=name,class_id=k,organ=organ,dice=value[0],hd95=value[1],
                        iou=value[2],assd=value[3],**dict(zip(("tp","tn","fp","fn"),counts))))
                else:
                    value=(legacy_dice(counts),)
                vals.append(value)
            case_values.append(vals)
            if full:
                avg=np.mean(vals,axis=0)
                case_rows.append(dict(case=name,dice=float(avg[0]),hd95=float(avg[1]),iou=float(avg[2]),assd=float(avg[3]),forward_seconds=fw,slices=len(gt)))
            if report:
                report.add_case(name,pred,gt,diag,matrices,confidence)
                save_case(out,name,image,gt,pred,save_png)
            del image,gt,pred,matrices
        data=np.asarray(case_values,dtype=float)
        organs=data.mean(axis=0)
        overall=organs.mean(axis=0)
        result=dict(cases=len(case_values),dice=float(overall[0]),per_organ=organs.tolist(),seconds=time.perf_counter()-start)
        if full:
            result.update(hd95=float(overall[1]),iou=float(overall[2]),assd=float(overall[3]),per_case=case_rows,per_case_organ=records)
            elapsed_forward=sum(row["forward_seconds"] for row in case_rows)
            result.update(forward_seconds=elapsed_forward,forward_slices_per_second=sum(row["slices"] for row in case_rows)/elapsed_forward if elapsed_forward else None,forward_timing="synchronized, includes first slice; not a warmed benchmark")
            if out:
                write_csv(out/"per_case_organ.csv",records)
                write_csv(out/"per_case.csv",case_rows)
                write_csv(out/"per_organ.csv",[dict(organ=n,**dict(zip(("dice","hd95","iou","assd"),v))) for n,v in zip(ORGANS,organs.tolist())])
                write_json(out/"metrics.json",result)
                lines=["========== SYNAPSE COMPLETE TEST =========="]
                for case in case_rows:
                    lines.append("CASE "+str(case))
                    lines.extend("  ORGAN "+str(r) for r in records if r["case"]==case["case"])
                lines.extend("ORGAN_MEAN "+str((n,v)) for n,v in zip(ORGANS,organs.tolist()))
                lines.append("OVERALL "+str({k:v for k,v in result.items() if k not in ("per_case","per_case_organ")}))
                logging.info("\n%s","\n".join(lines))
                report.finish()
        return result
    finally:
        model.train(was_training)

def train(a,m,device):
    cfg=vars(a).copy()
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in cfg.items()}
    cfg.update(model="milesial-UNet",input_channels=1,num_classes=9,optimizer="RMSprop",scheduler="constant",
               selection_split="test_vol_shared",train_sha256=m["train_sha256"],test_sha256=m["test_sha256"],
               data_root=str(Path(a.data_root or DEFAULT_DATA_ROOT).resolve()),train_path=m["train_path"],
               volume_path=m["volume_path"],list_dir=m["list_dir"],train_cases=m["train_cases"],test_cases=m["test_cases"],
               git_commit=git_head(),torch_version=torch.__version__,cuda_version=torch.version.cuda,
               python=sys.version,python_executable=sys.executable,pretrained=False)
    out=a.output_root/"Synapse"/"UNet"/f"bilinear_{a.bilinear}"/f"img_{a.img_size}"/f"batch_{a.batch_size}"/f"epochs_{a.epochs}"/"optimizer_RMSprop"/f"lr_{a.lr:g}"/f"seed_{a.seed}"/(("SMOKE_" if a.smoke else "")+timestamp())
    out.mkdir(parents=True,exist_ok=False)
    log_setup(out);write_json(out/"config.json",cfg);logging.info("CONFIG %s",cfg)
    model=model_for(cfg,device)
    logging.info("FILE_LOAD pretrained=none; train from scratch")
    describe_model(model,out,a.img_size,device)
    loader=DataLoader(TrainSlices(m,a.img_size),batch_size=a.batch_size,shuffle=True,num_workers=a.num_workers,
        pin_memory=device.type=="cuda",generator=torch.Generator().manual_seed(a.seed))
    opt=torch.optim.RMSprop(model.parameters(),lr=a.lr,weight_decay=a.weight_decay,momentum=a.momentum,foreach=True)
    scaler=torch.cuda.amp.GradScaler(enabled=bool(a.amp))
    board=[];best=-1.;last_full=None
    for epoch in range(1,(1 if a.smoke else a.epochs)+1):
        tick=time.perf_counter()
        model.train();total_loss=0.;samples=0
        for step,(x,y) in enumerate(loader):
            x,y=x.to(device),y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,enabled=bool(a.amp)):
                loss=loss_fn(model(x),y)
            if not torch.isfinite(loss):raise FloatingPointError("Nonfinite train loss")
            scaler.scale(loss).backward();scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(),a.gradient_clipping,error_if_nonfinite=not bool(a.amp))
            scaler.step(opt);scaler.update()
            total_loss+=float(loss.detach())*len(x);samples+=len(x)
            if a.smoke and step+1>=a.max_train_batches:break
        if not samples:raise RuntimeError("No train batches")
        score=evaluate(model,m,cfg,device,limit=a.max_test_cases if a.smoke else None)
        dice=score["dice"]
        row=dict(epoch=epoch,loss=total_loss/samples,lr=opt.param_groups[0]["lr"],dice=dice,seconds=time.perf_counter()-tick)
        row.update({n:v[0] for n,v in zip(SHORT,score["per_organ"])})
        append_row(out/"epoch_metrics.csv",row)
        logging.info("EPOCH %s",row)
        if a.smoke:
            save_weight(model,out/"SMOKE_epoch_001.pth")
            break
        enters=(dice*100>=a.top_n_threshold and (len(board)<a.top_n or dice>board[-1]["rank_dice"])) if a.top_n_enabled else dice>best
        last_full=None
        if enters:
            last_full=evaluate(model,m,cfg,device,full=True)
            name=filename(epoch,last_full,"" if a.top_n_enabled else "best_")
            save_weight(model,out/name)
            write_json(out/(Path(name).stem+"_metrics.json"),last_full)
            logging.info("TOPN_FULL epoch=%s dice=%.6f hd95=%.6f",epoch,last_full["dice"],last_full["hd95"])
            entry=dict(epoch=epoch,rank_dice=dice,checkpoint=name,**{k:v for k,v in last_full.items() if k not in ("per_case","per_case_organ")})
            board=sorted(board+[entry],key=lambda x:(-x["rank_dice"],x["epoch"]))
            cap=a.top_n if a.top_n_enabled else 1
            displaced=board[cap:];board=board[:cap]
            write_json(out/"topn_manifest.json",board)
            append_row(out/"topn_history.csv",dict(epoch=epoch,rank_dice=dice,checkpoint=name,hd95=last_full["hd95"]))
            for e in displaced:(out/e["checkpoint"]).unlink()
            best=max(best,dice)
        if epoch==a.epochs and a.save_last:
            if last_full is None:last_full=evaluate(model,m,cfg,device,full=True)
            last_name=filename(epoch,last_full,"last_")
            save_weight(model,out/last_name)
            write_json(out/(Path(last_name).stem+"_metrics.json"),last_full)
    if device.type=="cuda":
        write_json(out/"gpu_memory.json",dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
    logging.info("TRAIN_FINISHED %s",out)

def main():
    a=args_parser().parse_args()
    if a.mode=="test":
        if not a.checkpoint or not a.checkpoint.is_file():raise FileNotFoundError("Specify existing --checkpoint")
        a.checkpoint=a.checkpoint.resolve()
        cfg=json.loads((a.checkpoint.parent/"config.json").read_text(encoding="utf-8"))
        if cfg.get("model")!="milesial-UNet" or cfg.get("num_classes")!=9:raise ValueError("Invalid training config")
        a.img_size=int(cfg["img_size"]);a.seed=int(cfg["seed"])
        if a.data_root is None:
            a.data_root=cfg["data_root"]
            a.train_path=a.train_path or cfg["train_path"]
            a.volume_path=a.volume_path or cfg["volume_path"]
            a.list_dir=a.list_dir or cfg["list_dir"]
        if cfg.get("smoke") and not a.smoke:raise ValueError("Use --smoke 1 for a smoke checkpoint")
    if a.img_size<32 or min(a.batch_size,a.epochs,a.max_train_batches,a.max_test_cases)<1 or a.num_workers<0 or a.top_n<1 or not 0<=a.top_n_threshold<=100 or not math.isfinite(a.lr) or a.lr<=0:
        raise ValueError("Invalid numeric settings")
    m=protocol(a.data_root or DEFAULT_DATA_ROOT,a.train_path,a.volume_path,a.list_dir)
    if a.mode=="test" and any(m[k]!=cfg[k] for k in ("train_sha256","test_sha256")):
        raise ValueError("Dataset list hash differs from training")
    print("PROTOCOL",len(m["train_cases"]),len(m["test_cases"]),"train_slices",len(m["train"]),"test_cases",m["test_cases"],flush=True)
    if a.mode=="check":
        x,y=TrainSlices(m,a.img_size)[0]
        name,image,label=next(volumes(m))
        print('DATA_SAMPLE_CHECK',tuple(x.shape),tuple(y.shape),name,image.shape,label.shape,flush=True)
        return
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable; no silent CPU fallback")
    if a.amp and device.type!="cuda" and a.mode=="train":raise ValueError("AMP training requires CUDA")
    seconds=int(os.environ.get("TEST_TRACEBACK_SECONDS","0")) if a.mode=="test" else 0
    if seconds<0:raise ValueError("TEST_TRACEBACK_SECONDS must be nonnegative")
    if seconds:faulthandler.dump_traceback_later(seconds,repeat=True,exit=False)
    seed_everything(a.seed)
    if a.mode=="train":
        train(a,m,device)
    else:
        out=a.checkpoint.parent/(("SMOKE_" if a.smoke else "")+"test_synapse_"+a.checkpoint.stem[:64]+"_"+timestamp())
        out.mkdir(exist_ok=False)
        log_setup(out)
        write_json(out/"test_config.json",dict(training_config=cfg,checkpoint=str(a.checkpoint),
             checkpoint_sha256=sha256(a.checkpoint),device=str(device),save_png=a.save_png,save_probability=a.save_probability,
             resolved_data={k:m[k] for k in ("train_path","volume_path","list_dir")},smoke=a.smoke))
        if a.save_png:
            from io import BytesIO
            with BytesIO() as buf:render_png(np.zeros((16,16)),np.arange(256).reshape(16,16)%9,buf)
            logging.info("PNG_PREFLIGHT PASS")
        model=model_for(cfg,device)
        model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True),strict=True)
        logging.info("FILE_LOAD_SUCCESS checkpoint=%s strict=True",a.checkpoint)
        describe_model(model,out,a.img_size,device)
        evaluate(model,m,cfg,device,full=True,out=out,limit=a.max_test_cases if a.smoke else None,save_png=bool(a.save_png),save_probability=bool(a.save_probability))
        if device.type=="cuda":
            write_json(out/"gpu_memory.json",dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
        logging.info("TEST_FINISHED %s",out)

if __name__=="__main__":
    try:main()
    finally:faulthandler.cancel_dump_traceback_later()
