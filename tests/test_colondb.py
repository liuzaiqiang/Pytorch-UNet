import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from medical.colondb_data import paired_files, split_manifest, load_pair, preprocess, resolve_dataset, manifest_sha256, binary_metrics


class ColonDBDataTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/"polyp"/"target"/"CVC-ColonDB"
        for i,split in enumerate(("train","val","test")):
            folder=self.root/split
            (folder/"images").mkdir(parents=True)
            (folder/"masks").mkdir()
            Image.fromarray(np.full((19,27,3),i+20,np.uint8)).save(folder/"images"/f"{split}.jpg")
            mask=np.zeros((19,27),np.uint8);mask[2:9,3:13]=1 if i==0 else 255
            Image.fromarray(mask).save(folder/"masks"/f"{split}.png")

    def test_pairs_native_grid_and_binary(self):
        self.assertEqual(resolve_dataset(self.temp.name),self.root)
        paths,pairs=split_manifest(self.root,{},("train","val","test"))
        for split in pairs:
            image,mask=load_pair(pairs[split][0])
            self.assertEqual(image.size,(27,19))
            self.assertEqual(set(np.unique(mask)),{0,255})
            x,y=preprocess(image,mask,32)
            self.assertEqual(x.shape,(3,32,32))
            self.assertEqual(y.shape,(1,32,32))
            self.assertEqual(set(np.unique(y)),{0,1})

    def test_manifest_and_case_insensitive_pairing(self):
        folder=self.root/"test"
        (folder/"masks"/"test.png").rename(folder/"masks"/"TEST.png")
        pairs=paired_files(folder)
        expected=hashlib.sha256(b"test\ttest.jpg\tTEST.png\n").hexdigest()
        self.assertEqual(manifest_sha256(pairs),expected)
        (folder/"images"/"test.jpg").rename(folder/"images"/"train.jpg")
        (folder/"masks"/"TEST.png").rename(folder/"masks"/"TRAIN.png")
        with self.assertRaises(ValueError):split_manifest(self.root,{},("train","test"))

    def test_reference_mask_threshold_and_metrics(self):
        folder=self.root/"train"
        pair=(folder/"images"/"train.jpg",folder/"masks"/"train.png")
        gray=np.zeros((19,27),np.uint8)
        gray[0,:5]=[0,20,127,128,255]
        Image.fromarray(gray).save(pair[1])
        _,mask=load_pair(pair)
        self.assertEqual(np.asarray(mask)[0,:5].tolist(),[0,0,0,255,255])
        color=np.zeros((19,27,3),np.uint8);color[0,0]=[255,0,0]
        Image.fromarray(color).save(pair[1])
        _,mask=load_pair(pair)
        self.assertEqual(np.asarray(mask)[0,0],255)
        self.assertEqual(binary_metrics([0,0],[0,0])["dice"],1)
        self.assertEqual(binary_metrics([1,0],[0,1])["dice"],0)
        self.assertEqual(binary_metrics([1,1],[0,1])["iou"],.5)

    def test_unmatched_and_leakage(self):
        folder=self.root/"train"
        p=folder/"masks"/"train.png"
        p.rename(p.with_name("wrong.png"))
        with self.assertRaises(ValueError):paired_files(folder)
        p.with_name("wrong.png").rename(p)
        (self.root/"val"/"images"/"val.jpg").write_bytes((folder/"images"/"train.jpg").read_bytes())
        with self.assertRaises(ValueError):split_manifest(self.root,{},("train","val"))


if __name__=="__main__": unittest.main()
