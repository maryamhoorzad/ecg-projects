import glob
import os

import numpy as np
from PIL import Image


def find_pngs(img_root):
    """Map record name (e.g. '08329_lr') -> path of its PNG."""
    paths = glob.glob(f'{img_root}/**/*.png', recursive=True)
    return {os.path.basename(p).rsplit('-', 1)[0]: p for p in paths}


def load_images(df, img_root, width=512):
    """Images for the rows of df -> X uint8 (N, 1, H, W), y (N,)."""
    lookup = find_pngs(img_root)
    X = []
    for path in df['filename_lr']:
        im = Image.open(lookup[os.path.basename(path)]).convert('L')
        h = round(im.height * width / im.width)
        X.append(np.asarray(im.resize((width, h), Image.LANCZOS))[None])
    return np.stack(X), df['label'].to_numpy()