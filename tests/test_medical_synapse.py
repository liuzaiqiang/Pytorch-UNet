import tempfile
import unittest
from pathlib import Path
import h5py
import numpy as np
import torch
from medical.synapse import protocol,TrainSlices,volumes
from medical.run import legacy_dice,filename,loss_fn
from unet import UNet
from research_diagnostics import case_matrices,counts_from_matrix,pooled_author_metrics

class ProtocolTest(unittest.TestCase):
    def test_fixed_split(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"Synapse"
            t=root/"train_npz";v=root/"test_vol_h5";l=root/"lists/lists_Synapse"
            for p in (t,v,l):p.mkdir(parents=True)
            train=[f"case{i:04d}_slice000" for i in range(18)]
            test=[f"case{i:04d}" for i in range(18,30)]
            image=np.zeros((32,32),np.float32);gt=np.ones((32,32),np.uint8)
            for n in train:np.savez(t/(n+".npz"),image=image,label=gt)
            for n in test:
                with h5py.File(v/(n+".npy.h5"),"w") as f:
                    f["image"]=image[None];f["label"]=gt[None]
            (l/"train.txt").write_text("\n".join(train))
            (l/"test_vol.txt").write_text("\n".join(test))
            m=protocol(d)
            self.assertEqual((len(m["train_cases"]),len(m["test_cases"])),(18,12))
            x,y=TrainSlices(m,32)[0]
            self.assertEqual(tuple(x.shape),(1,32,32))
            self.assertEqual(y.dtype,torch.int64)
            self.assertEqual(next(volumes(m))[2].shape,(1,32,32))
            test[0]="case0000"
            (l/"test_vol.txt").write_text("\n".join(test))
            with self.assertRaises(ValueError):protocol(d)
    def test_metrics_and_name(self):
        gt=np.zeros((2,8,8),np.uint8);gt[:,2:5,2:5]=1
        matrix,_=case_matrices(gt,gt,9)
        counts=counts_from_matrix(matrix,1)
        self.assertEqual(counts,(18,110,0,0))
        self.assertEqual(legacy_dice(counts),1.)
        self.assertEqual(pooled_author_metrics(gt==1,gt==1,counts)[0],(1.,0.,1.,0.))
        s=dict(cases=12,dice=.84,hd95=18.45,per_organ=[[.8,1,1,1]]*8)
        self.assertEqual(filename(210,s),"epoch_210_dice_84.00_hd95_18.45_Aorta80.00_GB80.00_KL80.00_KR80.00_Liver80.00_PC80.00_SP80.00_SM80.00.pth")
    def test_forward_backward_strict_reload(self):
        torch.set_num_threads(2)
        m=UNet(1,9);x=torch.rand(2,1,32,32);y=torch.zeros(2,32,32,dtype=torch.long)
        opt=torch.optim.RMSprop(m.parameters(),lr=1e-5)
        old=m.outc.conv.weight.detach().clone()
        z=m(x);self.assertEqual(tuple(z.shape),(2,9,32,32))
        loss=loss_fn(z,y);loss.backward();opt.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(torch.equal(old,m.outc.conv.weight))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.pth";torch.save(m.state_dict(),p)
            other=UNet(1,9);other.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
            m.eval();other.eval()
            with torch.no_grad():torch.testing.assert_close(m(x),other(x))

if __name__=="__main__":unittest.main()
