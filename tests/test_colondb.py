import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from medical.colondb_data import paired_files, split_manifest, load_pair, preprocess, resolve_dataset


class ColonDBDataTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/"polyp"/"target"/"CVC-ColonDB"
        for i,split in enumerate(("train","val","test")):
            folder=self.root/split
            (folder/"images").mkdir(parents=True)
            (folder/"masks").mkdir()
            Image.fromarray(np.full((19,27,3),i+20,np.uint8)).save(folder/"images"/"sample.jpg")
            mask=np.zeros((19,27),np.uint8);mask[2:9,3:13]=1 if i==0 else 255
            Image.fromarray(mask).save(folder/"masks"/"sample.png")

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

    def test_unmatched_and_leakage(self):
        folder=self.root/"train"
        p=folder/"masks"/"sample.png"
        p.rename(p.with_name("wrong.png"))
        with self.assertRaises(ValueError):paired_files(folder)
        p.with_name("wrong.png").rename(p)
        (self.root/"val"/"images"/"sample.jpg").write_bytes((folder/"images"/"sample.jpg").read_bytes())
        with self.assertRaises(ValueError):split_manifest(self.root,{},("train","val"))


if __name__=="__main__": unittest.main()
