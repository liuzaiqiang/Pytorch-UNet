"""Synapse fixed 18/12 protocol; no random patient partition."""
from pathlib import Path
import hashlib
import random
import re
import h5py
import numpy as np
import torch
from scipy.ndimage import rotate, zoom
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT.joinpath("..","..","..","..","data").resolve()
ORGANS = ("aorta","gallbladder","left kidney","right kidney","liver","pancreas","spleen","stomach")
SHORT = ("Aorta","GB","KL","KR","Liver","PC","SP","SM")

def read_ids(path):
    # Keep the original list order; never shuffle or rewrite a shared manifest.
    content = path.read_bytes()
    ids = content.decode("utf-8-sig").splitlines()
    ids = [x.strip() for x in ids if x.strip()]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or duplicate entries in "+str(path))
    return ids,hashlib.sha256(content).hexdigest()

def protocol(root, train_path=None, volume_path=None, list_dir=None):
    root=Path(root).resolve()/"Synapse"
    train_path=Path(train_path or root/"train_npz").resolve()
    volume_path=Path(volume_path or root/"test_vol_h5").resolve()
    list_dir=Path(list_dir or root/"lists/lists_Synapse").resolve()
    train,train_hash=read_ids(list_dir/"train.txt")
    test,test_hash=read_ids(list_dir/"test_vol.txt")
    def patient(name,training):
        pattern=r"(case\d+)_slice\d+" if training else r"(case\d+)"
        match=re.fullmatch(pattern,name)
        if not match:
            raise ValueError("Unexpected Synapse sample ID: "+name)
        return match.group(1)
    tr={patient(x,True) for x in train}
    te={patient(x,False) for x in test}
    if len(tr)!=18 or len(te)!=12 or len(test)!=12 or tr&te:
        raise ValueError(f"Expected 18 train and 12 disjoint test patients, got {len(tr)}/{len(te)} overlap={tr&te}")
    missing=[str(folder/(x+suffix)) for ids,folder,suffix in ((train,train_path,".npz"),(test,volume_path,".npy.h5")) for x in ids if not (folder/(x+suffix)).is_file() or (folder/(x+suffix)).stat().st_size==0]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing/empty samples: {missing[:10]}")
    return dict(train=train,test=test,train_path=str(train_path),volume_path=str(volume_path),list_dir=str(list_dir),
                train_cases=sorted(tr),test_cases=sorted(te),train_sha256=train_hash,test_sha256=test_hash)

def checked(image,label,ndim,name):
    if image.shape!=label.shape or image.ndim!=ndim or not image.size:
        raise ValueError("Invalid shapes for "+name)
    if not np.isfinite(image).all() or not np.isfinite(label).all():
        raise ValueError("Nonfinite image or label: "+name)
    if label.min()<0 or label.max()>8 or not np.equal(label,np.floor(label)).all():
        raise ValueError("Expected integer label IDs 0..8: "+name)
    return image.astype(np.float32,copy=False),label.astype(np.uint8,copy=False)

def resize(x,size,order):
    if x.shape==tuple(size):
        return x
    return zoom(x,tuple(b/a for a,b in zip(x.shape,size)),order=order)

class TrainSlices(Dataset):
    def __init__(self,manifest,size):
        self.ids=manifest["train"]
        self.root=Path(manifest["train_path"])
        self.size=(size,size)
    def __len__(self):
        return len(self.ids)
    def __getitem__(self,index):
        name=self.ids[index]
        # NPZ is a zip container: close it immediately after reading both arrays.
        with np.load(self.root/(name+".npz"),allow_pickle=False) as f:
            image,label=checked(f["image"],f["label"],2,name)
        # Follow the EMCAD shared preprocessing rather than Carvana RGB scaling.
        if random.random()>.5:
            k=np.random.randint(0,4);axis=np.random.randint(0,2)
            image=np.flip(np.rot90(image,k),axis=axis)
            label=np.flip(np.rot90(label,k),axis=axis)
        elif random.random()>.5:
            angle=np.random.randint(-20,20)
            image=rotate(image,angle,order=0,reshape=False)
            label=rotate(label,angle,order=0,reshape=False)
        image=resize(image,self.size,3)
        label=resize(label,self.size,0)
        return torch.from_numpy(np.ascontiguousarray(image,np.float32))[None],torch.from_numpy(np.ascontiguousarray(label,np.int64))

def volumes(manifest,limit=None):
    # Read one patient at a time in the main process; no DataLoader IPC for H5.
    for name in manifest["test"][:limit]:
        with h5py.File(Path(manifest["volume_path"])/(name+".npy.h5"),"r") as f:
            image,label=checked(f["image"][:],f["label"][:],3,name)
        yield name,image,label
