"""Synthetic end-to-end test of crowdlib.prep on a fake ShanghaiTech layout (local only)."""
import json, pathlib, shutil, sys, time
import numpy as np, pandas as pd
from PIL import Image
from scipy.io import savemat

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from crowdlib import selftest, prep
from crowdlib.common import subset, load_points

selftest.run()

import tempfile
root = pathlib.Path(tempfile.gettempdir()) / "litedense_e2e"
shutil.rmtree(root, ignore_errors=True)
ext, proc, local = root / "raw", root / "processed", root / "local"
rng = np.random.default_rng(1)
rows = []
for part, n_img, (h, w), dens in [("A", 6, (590, 870), 900), ("B", 6, (768, 1024), 120)]:
    for split in ("train", "test"):
        idir = ext / "ShanghaiTech" / f"part_{part}" / f"{split}_data" / "images"
        gdir = idir.parent / "ground-truth"
        idir.mkdir(parents=True); gdir.mkdir(parents=True)
        for i in range(1, n_img + 1):
            mode = "L" if (part == "A" and i == 2) else "RGB"
            Image.new(mode, (w, h)).save(idir / f"IMG_{i}.jpg")
            n = int(rng.integers(dens // 2, dens))
            pts = rng.uniform([-5, -5], [w + 5, h + 5], size=(n, 2))  # some out of bounds
            rec = np.zeros((1, 1), dtype=[("location", "O"), ("number", "O")])
            rec[0, 0]["location"] = pts; rec[0, 0]["number"] = np.array([[float(n)]])
            cell = np.empty((1, 1), dtype=object); cell[0, 0] = rec
            savemat(gdir / f"GT_IMG_{i}.mat", {"image_info": cell})
            rows.append(dict(part=part, split=split, image=f"IMG_{i}.jpg", width=w, height=h, mode=mode, count=n,
                             img_path=str((idir / f"IMG_{i}.jpg").relative_to(ext)),
                             gt_path=str((gdir / f"GT_IMG_{i}.mat").relative_to(ext))))
manifest = pd.DataFrame(rows)
split_def = {p: {"train": ["IMG_1.jpg", "IMG_2.jpg", "IMG_3.jpg", "IMG_4.jpg"], "val": ["IMG_5.jpg", "IMG_6.jpg"]} for p in "AB"}

# test guard
try:
    subset(manifest, split_def, "A", "test"); raise SystemExit("guard FAILED")
except PermissionError:
    print("test-set guard works")

for part in "AB":
    s = prep.build_points(manifest, split_def, part, extract_root=ext, processed=proc)
    print(json.dumps(s))
    t = time.time()
    st = prep.ensure_density_cache(manifest, split_def, part, processed=proc, local=local)
    assert st["max_abs_sum_error"] < 1e-2, st
    st2 = prep.ensure_density_cache(manifest, split_def, part, processed=proc, local=local, verbose=False)
    assert st2["newly_rendered"] == 0
    assert not (prep.density_dir(part, local=local) / "IMG_7.npy").exists()
print("rendered dirs contain only train/val:", sorted(p.name for p in prep.density_dir("A", local=local).iterdir()))
img = prep.load_image_rgb(manifest.iloc[1].img_path, extract_root=ext)
print("greyscale image loaded as", img.shape)
print("E2E OK")
