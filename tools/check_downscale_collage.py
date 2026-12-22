"""
check_downscale_collage.py - Sensitivity check for downscale_kaggle_test.py without
solid-color padding borders: packs 4 (2x2, 0.5x), 16 (4x4, 0.25x), or 64 (8x8, 0.125x)
Kaggle test images into 640x640 grids (similar to YOLO mosaic augmentation).
"""
import argparse, json, os, sys
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_v2 as E
import downscale_kaggle_test as D


def make_grid_dataset(base, k):
    """Pack k*k images into each 640x640 canvas (scale = 1/k)."""
    cell = 640 // k
    eff = cell / 640.0
    out = []
    n_per = k * k
    for s in range(0, len(base), n_per):
        chunk = base[s:s + n_per]
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        gts = []
        for idx, (img, gt) in enumerate(chunk):
            r, c = divmod(idx, k)
            y0, x0 = r * cell, c * cell
            canvas[y0:y0 + cell, x0:x0 + cell] = cv2.resize(img, (cell, cell), interpolation=cv2.INTER_AREA)
            if len(gt):
                g = gt.copy()
                g[:, [1, 3]] = g[:, [1, 3]] * eff + x0
                g[:, [2, 4]] = g[:, [2, 4]] * eff + y0
                keep = ((g[:, 3] - g[:, 1]) >= 1.0) & ((g[:, 4] - g[:, 2]) >= 1.0)
                if keep.any():
                    gts.append(g[keep])
        out.append((canvas, np.concatenate(gts, axis=0) if gts else np.zeros((0, 5), np.float32)))
    return out


def main():
    from ultralytics import YOLO
    img_dir = "D:/PROGRAMMING/dr shimaa/Bird vs Drone kaggel/Dataset_clean/test/images"
    lbl_dir = "D:/PROGRAMMING/dr shimaa/Bird vs Drone kaggel/Dataset_clean/test/labels"
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    base = []
    for f in files:
        im = cv2.imread(os.path.join(img_dir, f))
        h0, w0 = im.shape[:2]
        img, s, left, top = E.letterbox(im, 640)
        stem = Path(f).stem
        gt = E.load_gt(os.path.join(lbl_dir, stem + ".txt"), stem, w0, h0, s, left, top)
        base.append((img, gt))

    name_to_idx = {n.lower(): i for i, n in enumerate(E.CLASS_NAMES)}
    out = {}
    for k in (2, 4, 8):
        ds = make_grid_dataset(base, k)
        out[f"{k}x{k}"] = {}
        print(f"\nGrid {k}x{k} (scale={1/k:.3g}x, cell={640//k}px, {len(ds)} sheets):")
        for label, ckpt in D.YOLO_MODELS:
            ym = YOLO(ckpt)
            cls_map = {int(key): name_to_idx[str(v).lower()] for key, v in ym.names.items()}
            r = D.eval_dataset_yolo(ym, cls_map, ds, batch_size=16, device=0)
            out[f"{k}x{k}"][label] = r
            o, b, d = r["overall"], r["per_class"]["Bird"], r["per_class"]["Drone"]
            print(f"  {label:20s}: mAP50={100*o['mAP50']:.1f}% mAP50-95={100*o['mAP50_95']:.1f}% | "
                  f"Bird AP50={100*b['AP50']:.1f}% R={100*b['R']:.1f}% | "
                  f"Drone AP50={100*d['AP50']:.1f}% R={100*d['R']:.1f}%")
    json.dump(out, open("runs/downscaled_kaggle/grid_results.json", "w"), indent=2)
    print("Saved runs/downscaled_kaggle/grid_results.json")


if __name__ == "__main__":
    main()
