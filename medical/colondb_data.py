"""Fixed, explicitly separated ColonDB splits; never repartition shared data."""
from pathlib import Path
import hashlib
import random
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT.joinpath("..", "..", "..", "..", "data").resolve()
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
RESAMPLE = getattr(Image, "Resampling", Image)
TRANSPOSE = getattr(Image, "Transpose", Image)


def resolve_dataset(data_root=None, dataset_root=None):
    if dataset_root:
        return Path(dataset_root).resolve()
    base = Path(data_root or DEFAULT_DATA_ROOT).resolve()
    bases = (base / "polyp" / "target", base)
    candidates = [folder / name for folder in bases for name in ("CVC-ColonDB", "ColonDB") if (folder / name).is_dir()]
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one ColonDB directory under {base}; set DATASET_ROOT explicitly")
    return candidates[0]


def paired_files(split_dir):
    def index(folder):
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        result = {}
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in EXTS:
                if path.stem in result:
                    raise ValueError(f"Duplicate stem {path.stem} in {folder}")
                result[path.stem] = path
        return result
    images = index(Path(split_dir) / "images")
    masks = index(Path(split_dir) / "masks")
    if not images or images.keys() != masks.keys():
        raise ValueError(f"Empty or unmatched image/mask pairs in {split_dir}; "
                         f"missing masks={sorted(images.keys()-masks.keys())[:10]}, "
                         f"missing images={sorted(masks.keys()-images.keys())[:10]}")
    return [(images[k], masks[k]) for k in sorted(images)]


def split_manifest(root, overrides, splits):
    paths, pairs = {}, {}
    # A duplicate image filename alone can be legitimate across folders; detect actual identical images.
    seen = {}
    for split in splits:
        paths[split] = str(Path(overrides.get(split) or Path(root)/split).resolve())
        pairs[split] = paired_files(paths[split])
        for image, _ in pairs[split]:
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in seen and seen[digest] != split:
                raise ValueError(f"Identical image across {seen[digest]} and {split}: {image}")
            seen[digest] = split
    return paths, pairs


def load_pair(pair):
    with Image.open(pair[0]) as src:
        image = src.convert("RGB")
    with Image.open(pair[1]) as src:
        mask = np.array(src.convert("L"))
    if image.size != (mask.shape[1], mask.shape[0]):
        raise ValueError(f"Image/mask dimensions differ: {pair}")
    # Match EMCAD binary mask conversion for 0/1 and 0/255 masks.
    binary = mask > 20 if mask.max() > 127 else mask >= 1
    return image, Image.fromarray(binary.astype(np.uint8)*255)


def preprocess(image, mask, size, augment=False):
    if augment:
        if random.random() < .5:
            angle = random.uniform(-90, 90)
            image = image.rotate(angle, resample=RESAMPLE.BILINEAR)
            mask = mask.rotate(angle, resample=RESAMPLE.NEAREST)
        for direction in (TRANSPOSE.FLIP_LEFT_RIGHT, TRANSPOSE.FLIP_TOP_BOTTOM):
            if random.random() < .5:
                image, mask = image.transpose(direction), mask.transpose(direction)
    x = np.asarray(image.resize((size,size), RESAMPLE.BILINEAR), dtype=np.float32)/255.
    x = (x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    y = (np.asarray(mask.resize((size,size), RESAMPLE.NEAREST))>0).astype(np.float32)
    return np.ascontiguousarray(x.transpose(2,0,1)), y[None]
