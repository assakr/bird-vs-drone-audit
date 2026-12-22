"""
downscale_kaggle_test.py - Downscale Kaggle test images on a 640x640 canvas to isolate
target-size effects from data-source shift (same scenes, camera, and annotator).

For each scale factor k in [1.0, 0.5, 0.25, 0.125, 0.0625], each letterboxed 640x640
Kaggle test image is resized to round(640*k) x round(640*k) and centered on a 640x640 canvas.
GT boxes are scaled identically and filtered with evaluate_v2's rule (w>=1 and h>=1).
Two padding fills are supported:
  border  per-image median color of the outer 4-pixel border (minimizes artificial seam)
  gray    constant YOLO letterbox gray (114, 114, 114) (padding sensitivity check)

Usage (from code/lcms_db):
  python tools/downscale_kaggle_test.py
"""
import argparse, json, os, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CODE_DIR))
import evaluate_v2 as E

CLASS_NAMES = E.CLASS_NAMES
IOU_THRS = E.IOU_THRS

YOLO_MODELS = [
    ("YOLOv8s (scratch)", "runs/baselines/yolov8s-scratch/weights/best.pt"),
    ("YOLOv8s (COCO)", "runs/baselines/yolov8s/weights/best.pt"),
    ("YOLOv8s-P2 (COCO)", "runs/baselines/yolov8s-p2/weights/best.pt"),
]


def make_downscaled(img, gt, scale, pad_mode="border", res=640):
    if scale >= 1.0:
        return img, gt
    new_sz = max(1, int(round(res * scale)))
    small = cv2.resize(img, (new_sz, new_sz), interpolation=cv2.INTER_AREA)
    if pad_mode == "gray":
        color = (114, 114, 114)
    else:
        top_b = img[:4, :, :].reshape(-1, 3)
        bot_b = img[-4:, :, :].reshape(-1, 3)
        lef_b = img[:, :4, :].reshape(-1, 3)
        rig_b = img[:, -4:, :].reshape(-1, 3)
        med = np.median(np.concatenate([top_b, bot_b, lef_b, rig_b], axis=0), axis=0)
        color = tuple(int(v) for v in med)
    canvas = np.full((res, res, 3), color, dtype=np.uint8)
    off = (res - new_sz) // 2
    canvas[off:off + new_sz, off:off + new_sz] = small
    if len(gt) == 0:
        return canvas, gt
    g = gt.copy()
    eff = new_sz / float(res)
    g[:, [1, 3]] = g[:, [1, 3]] * eff + off
    g[:, [2, 4]] = g[:, [2, 4]] * eff + off
    keep = ((g[:, 3] - g[:, 1]) >= 1.0) & ((g[:, 4] - g[:, 2]) >= 1.0)
    return canvas, g[keep]


def eval_dataset_yolo(ym, cls_map, data, batch_size=32, imgsz=640, conf_floor=0.001,
                      nms_iou=0.6, max_det=300, op_conf=0.25, device=0):
    recs, gts = [], []
    imgs = [x[0] for x in data]
    all_gt = [x[1] for x in data]
    for s in range(0, len(imgs), batch_size):
        batch = imgs[s:s + batch_size]
        res = ym.predict(batch, imgsz=imgsz, conf=conf_floor, iou=nms_iou, max_det=max_det,
                         device=device, agnostic_nms=False, verbose=False, stream=False)
        for k, r in enumerate(res):
            idx = s + k
            gt = all_gt[idx]
            b = r.boxes
            if b is None or len(b) == 0:
                det = np.zeros((0, 6), np.float32)
            else:
                c = np.array([cls_map[int(cl)] for cl in b.cls.cpu().numpy()], np.float32)[:, None]
                det = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], c], 1).astype(np.float32)
            tp, gidx = E.match_image(det, gt)
            for j in range(len(det)):
                recs.append((idx, int(det[j, 5]), float(det[j, 4]), tp[j]))
            for g in range(len(gt)):
                gts.append((idx, int(gt[g, 0])))
    return summarize_recs(recs, gts, op_conf)


def eval_dataset_lcms(model, strides, center_decode, dev, data, res=640,
                      conf_floor=0.001, nms_iou=0.6, max_det=300, op_conf=0.25):
    recs, gts = [], []
    for idx, (img, gt) in enumerate(data):
        with torch.no_grad():
            preds = model(E.to_tensor(img).to(dev))
        det = E.decode(preds, strides, res, conf_thr=conf_floor, iou_thr=nms_iou,
                       max_det=max_det, center_decode=center_decode)
        tp, gidx = E.match_image(det, gt)
        for j in range(len(det)):
            recs.append((idx, int(det[j, 5]), float(det[j, 4]), tp[j]))
        for g in range(len(gt)):
            gts.append((idx, int(gt[g, 0])))
    return summarize_recs(recs, gts, op_conf)


def summarize_recs(recs, gts, op_conf=0.25):
    conf = np.array([r[2] for r in recs]) if recs else np.zeros(0)
    dcls = np.array([r[1] for r in recs]) if recs else np.zeros(0, int)
    TP = np.array([r[3] for r in recs]).reshape(-1, len(IOU_THRS)) if recs else np.zeros((0, len(IOU_THRS)), bool)
    gcls = np.array([g[1] for g in gts])
    per_class = {}
    ap50s, ap5095s = [], []
    for c in range(2):
        m = dcls == c
        ngt = int((gcls == c).sum())
        a50, _, _ = E.ap_from(TP[m, 0], conf[m], ngt)
        aall = [E.ap_from(TP[m, t], conf[m], ngt)[0] for t in range(len(IOU_THRS))]
        a5095 = float(np.mean(aall))
        mo = m & (conf >= op_conf)
        tpn = int(TP[mo, 0].sum())
        fpn = int(mo.sum() - tpn)
        P = tpn / max(tpn + fpn, 1)
        R = tpn / max(ngt, 1)
        per_class[CLASS_NAMES[c]] = {"AP50": a50, "AP50_95": a5095, "P": P, "R": R,
                                     "TP": tpn, "FP": fpn, "FN": ngt - tpn, "n_gt": ngt}
        ap50s.append(a50)
        ap5095s.append(a5095)
    return {
        "overall": {"mAP50": float(np.nanmean(ap50s)), "mAP50_95": float(np.nanmean(ap5095s)),
                    "FP_025": per_class["Bird"]["FP"] + per_class["Drone"]["FP"]},
        "per_class": per_class,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="D:/PROGRAMMING/dr shimaa/Bird vs Drone kaggel/Dataset_clean/test/images")
    ap.add_argument("--labels", default="D:/PROGRAMMING/dr shimaa/Bird vs Drone kaggel/Dataset_clean/test/labels")
    ap.add_argument("--scales", nargs="+", type=float, default=[1.0, 0.5, 0.25, 0.125, 0.0625])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="runs/downscaled_kaggle")
    ap.add_argument("--include-lcms", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ydev = int(args.device) if args.device.isdigit() else args.device

    files = sorted(f for f in os.listdir(args.images) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    base = []
    for f in files:
        im = cv2.imread(os.path.join(args.images, f))
        h0, w0 = im.shape[:2]
        img, s, left, top = E.letterbox(im, 640)
        stem = Path(f).stem
        gt = E.load_gt(os.path.join(args.labels, stem + ".txt"), stem, w0, h0, s, left, top)
        base.append((img, gt))
    print(f"Loaded {len(base)} Kaggle test images.", flush=True)

    # Build datasets for border fill (all scales) + gray fill sensitivity check (0.125, 0.0625)
    configs = [("border", sc) for sc in args.scales]
    for sc in args.scales:
        if sc <= 0.125:
            configs.append(("gray", sc))

    datasets = {}
    size_info = {}
    for pad_mode, sc in configs:
        data = [make_downscaled(im, gt, sc, pad_mode) for im, gt in base]
        key = f"{pad_mode}_{sc:g}"
        datasets[key] = data
        if pad_mode == "border":
            bmax = [max(g[3] - g[1], g[4] - g[2]) for _, gt in data for g in gt if g[0] == 0]
            dmax = [max(g[3] - g[1], g[4] - g[2]) for _, gt in data for g in gt if g[0] == 1]
            size_info[f"{sc:g}"] = {
                "patch_px": int(round(640 * sc)),
                "n_bird": len(bmax), "bird_median_max": float(np.median(bmax)),
                "n_drone": len(dmax), "drone_median_max": float(np.median(dmax)),
            }
            print(f"  scale {sc:g} (patch {int(round(640*sc))}px): "
                  f"bird n={len(bmax)} med={np.median(bmax):.1f}px | "
                  f"drone n={len(dmax)} med={np.median(dmax):.1f}px", flush=True)

    results = {"size_info": size_info, "runs": {}}
    name_to_idx = {n.lower(): i for i, n in enumerate(CLASS_NAMES)}

    for label, ckpt in YOLO_MODELS:
        print(f"\n=== {label} ===", flush=True)
        ym = YOLO(ckpt)
        cls_map = {int(k): name_to_idx[str(v).lower()] for k, v in ym.names.items()}
        results["runs"][label] = {}
        for pad_mode, sc in configs:
            key = f"{pad_mode}_{sc:g}"
            r = eval_dataset_yolo(ym, cls_map, datasets[key], batch_size=args.batch, device=ydev)
            results["runs"][label][key] = r
            o, b, d = r["overall"], r["per_class"]["Bird"], r["per_class"]["Drone"]
            print(f"  {key:14s}: mAP50={100*o['mAP50']:.1f}% mAP50-95={100*o['mAP50_95']:.1f}% | "
                  f"Bird AP50={100*b['AP50']:.1f}% R={100*b['R']:.1f}% | "
                  f"Drone AP50={100*d['AP50']:.1f}% R={100*d['R']:.1f}%", flush=True)

    if args.include_lcms:
        print("\n=== LCMS-DB (final) ===", flush=True)
        from models.lcms_db import build_model, load_checkpoint
        from train import load_config
        cfg = load_config("runs/final_full_budget/config.yaml")
        dev = torch.device(f"cuda:{ydev}" if isinstance(ydev, int) else ydev)
        model = build_model(cfg)
        model, _ = load_checkpoint(model, "runs/final_full_budget/best.pt", str(dev))
        model.eval()
        cd = getattr(model.head, "center_decode", "sigmoid")
        results["runs"]["LCMS-DB (final)"] = {}
        for pad_mode, sc in configs:
            key = f"{pad_mode}_{sc:g}"
            r = eval_dataset_lcms(model, model.strides, cd, dev, datasets[key])
            results["runs"]["LCMS-DB (final)"][key] = r
            o, b, d = r["overall"], r["per_class"]["Bird"], r["per_class"]["Drone"]
            print(f"  {key:14s}: mAP50={100*o['mAP50']:.1f}% mAP50-95={100*o['mAP50_95']:.1f}% | "
                  f"Bird AP50={100*b['AP50']:.1f}% R={100*b['R']:.1f}% | "
                  f"Drone AP50={100*d['AP50']:.1f}% R={100*d['R']:.1f}%", flush=True)

    json.dump(results, open(out_dir / "results.json", "w"), indent=2)

    lines = [
        "## Downscaled Kaggle test split (zero source shift, same scenes and annotator)",
        "",
        "| Model | Pad | Scale | Patch px | Bird med px | Drone med px | mAP50 | mAP50-95 | Bird AP50 | Drone AP50 | Bird R@0.25 | Drone R@0.25 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, rdict in results["runs"].items():
        for pad_mode, sc in configs:
            key = f"{pad_mode}_{sc:g}"
            r = rdict[key]
            si = size_info[f"{sc:g}"]
            o, b, d = r["overall"], r["per_class"]["Bird"], r["per_class"]["Drone"]
            lines.append(
                f"| {label} | {pad_mode} | {sc:g}x | {si['patch_px']} | {si['bird_median_max']:.1f} | {si['drone_median_max']:.1f} | "
                f"{100*o['mAP50']:.1f} | {100*o['mAP50_95']:.1f} | {100*b['AP50']:.1f} | {100*d['AP50']:.1f} | "
                f"{100*b['R']:.1f} | {100*d['R']:.1f} |"
            )
    (out_dir / "DOWNSCALED_KAGGLE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out_dir / 'results.json'} and {out_dir / 'DOWNSCALED_KAGGLE.md'}", flush=True)


if __name__ == "__main__":
    main()
