"""
external_tiled.py - Tiled inference and GT-centered crop diagnostic on External_birdrone.

Evaluates Kaggle-trained Ultralytics detectors on External_birdrone WITHOUT retraining,
using the exact matching, class-aware NMS, and Ultralytics-style 101-point AP logic from
tools/evaluate_v2.py (conf floor 0.001, NMS IoU 0.6, max_det 300).

Modes:
  1x1    full 640x640 image (sanity check against existing eval_v2.json)
  2x2    4 overlapping 384x384 tiles resized to 640x640 (1.67x zoom)
  3x3    9 overlapping 256x256 tiles resized to 640x640 (2.50x zoom)
  4x4   16 overlapping 192x192 tiles resized to 640x640 (3.33x zoom)
  oracle diagnostic recall on GT-centered square crops (max(64, 3*max_side)) resized to
         640x640 for a fixed random sample of birds and drones (NOT a deployable score).

Usage (from code/lcms_db):
  python tools/external_tiled.py --grids 1x1 2x2 3x3 4x4 --oracle
"""
import argparse, json, os, random, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_v2 as E

CLASS_NAMES = E.CLASS_NAMES
IOU_THRS = E.IOU_THRS

GRID_SPECS = {
    # name: (tile_size, list of top-left coordinates along each axis for a 640x640 image)
    "1x1": (640, [0]),
    "2x2": (384, [0, 256]),
    "3x3": (256, [0, 192, 384]),
    "4x4": (192, [0, 149, 299, 448]),
}

DEFAULT_MODELS = [
    ("YOLOv8s (scratch)", "runs/baselines/yolov8s-scratch/weights/best.pt"),
    ("YOLOv8s (COCO)", "runs/baselines/yolov8s/weights/best.pt"),
    ("YOLOv8s-P2 (COCO)", "runs/baselines/yolov8s-p2/weights/best.pt"),
]


def load_images_and_gt(img_dir, lbl_dir, res=640):
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    items = []
    for f in files:
        im = cv2.imread(os.path.join(img_dir, f))
        if im is None:
            continue
        h0, w0 = im.shape[:2]
        img, s, left, top = E.letterbox(im, res)
        stem = Path(f).stem
        gt = E.load_gt(os.path.join(lbl_dir, stem + ".txt"), stem, w0, h0, s, left, top)
        items.append((f, img, gt))
    return items


def run_tiled_for_model(ym, cls_map, items, grid_name, batch_size=32, imgsz=640,
                        conf_floor=0.001, nms_iou=0.6, max_det=300, op_conf=0.25, device=0):
    tile_sz, coords = GRID_SPECS[grid_name]
    scale = tile_sz / float(imgsz)
    origins = [(x0, y0) for y0 in coords for x0 in coords]
    n_tiles = len(origins)

    recs = []
    gts = []
    n_gt_ge32 = [0, 0]
    hit25_ge32 = [0, 0]
    t0 = time.perf_counter()

    # Batch tiles across images for high GPU utilization
    tile_buf = []
    meta_buf = []  # (img_idx, x0, y0)
    per_img_dets = [[] for _ in range(len(items))]

    def flush():
        if not tile_buf:
            return
        results = ym.predict(
            tile_buf, imgsz=imgsz, conf=conf_floor, iou=nms_iou, max_det=max_det,
            device=device, agnostic_nms=False, verbose=False, stream=False
        )
        for r, (idx, x0, y0) in zip(results, meta_buf):
            b = r.boxes
            if b is None or len(b) == 0:
                continue
            xyxy = b.xyxy.cpu().numpy().astype(np.float32)
            # Map from upsampled tile (0..imgsz) back to full 640x640 image
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]] * scale + x0
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]] * scale + y0
            xyxy = np.clip(xyxy, 0.0, 640.0)
            # Clip to tile region slightly relaxed? Keep all valid boxes
            conf = b.conf.cpu().numpy().astype(np.float32)[:, None]
            cls = np.array([cls_map[int(k)] for k in b.cls.cpu().numpy()], np.float32)[:, None]
            per_img_dets[idx].append(np.concatenate([xyxy, conf, cls], axis=1))
        tile_buf.clear()
        meta_buf.clear()

    for idx, (f, img, gt) in enumerate(items):
        for (x0, y0) in origins:
            crop = img[y0:y0 + tile_sz, x0:x0 + tile_sz]
            if tile_sz != imgsz:
                crop = cv2.resize(crop, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
            tile_buf.append(crop)
            meta_buf.append((idx, x0, y0))
            if len(tile_buf) >= batch_size:
                flush()
        if (idx + 1) % 500 == 0:
            print(f"    [{grid_name}] predicted {idx + 1}/{len(items)} images ({time.perf_counter()-t0:.1f}s)", flush=True)
    flush()

    # Merge tiles per image with class-aware batched NMS and score with evaluate_v2 logic
    for idx, (f, img, gt) in enumerate(items):
        if per_img_dets[idx]:
            all_d = np.concatenate(per_img_dets[idx], axis=0)
            if n_tiles > 1:
                bt = torch.from_numpy(all_d[:, :4])
                st = torch.from_numpy(all_d[:, 4])
                ct = torch.from_numpy(all_d[:, 5])
                keep = torchvision.ops.batched_nms(bt, st, ct, nms_iou)[:max_det].numpy()
                det = all_d[keep]
            else:
                det = all_d[:max_det]
        else:
            det = np.zeros((0, 6), np.float32)

        tp, gidx = E.match_image(det, gt)
        for k in range(len(det)):
            gi = gidx[k]
            gs = E.size_bucket(gt[gi, 3] - gt[gi, 1], gt[gi, 4] - gt[gi, 2]) if gi >= 0 else None
            ds = E.size_bucket(det[k, 2] - det[k, 0], det[k, 3] - det[k, 1])
            recs.append((idx, int(det[k, 5]), float(det[k, 4]), tp[k], gs, ds))
        for g in range(len(gt)):
            gc = int(gt[g, 0])
            gw, gh = gt[g, 3] - gt[g, 1], gt[g, 4] - gt[g, 2]
            gts.append((idx, gc, E.size_bucket(gw, gh)))

        # Also track COCO-style >= 32x32 px recall at conf 0.25 (exact match to external_size_subset.py)
        for c in (0, 1):
            gm = gt[gt[:, 0] == c]
            dm = det[(det[:, 5] == c) & (det[:, 4] >= op_conf)]
            if len(gm) == 0:
                continue
            ga = (gm[:, 3] - gm[:, 1]) * (gm[:, 4] - gm[:, 2])
            valid = ga >= 32 * 32
            n_gt_ge32[c] += int(valid.sum())
            if len(dm) == 0 or not valid.any():
                continue
            iou = E.box_iou(dm[:, :4], gm[:, 1:5])
            used = np.zeros(len(gm), bool)
            for k in np.argsort(-dm[:, 4]):
                cand = np.where((iou[k] >= 0.5) & ~used & valid)[0]
                if len(cand):
                    j = cand[np.argmax(iou[k, cand])]
                    used[j] = True
            hit25_ge32[c] += int((used & valid).sum())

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
        per_class[CLASS_NAMES[c]] = {
            "AP50": a50, "AP50_95": a5095, "P": P, "R": R,
            "TP": tpn, "FP": fpn, "FN": ngt - tpn, "n_gt": ngt,
            "R_ge32": hit25_ge32[c] / max(n_gt_ge32[c], 1),
            "n_gt_ge32": n_gt_ge32[c],
        }
        ap50s.append(a50)
        ap5095s.append(a5095)

    elapsed = time.perf_counter() - t0
    return {
        "grid": grid_name,
        "tile_size": tile_sz,
        "n_tiles": n_tiles,
        "zoom": round(imgsz / tile_sz, 2),
        "images": len(items),
        "elapsed_s": round(elapsed, 1),
        "overall": {
            "mAP50": float(np.nanmean(ap50s)),
            "mAP50_95": float(np.nanmean(ap5095s)),
            "FP_025": per_class["Bird"]["FP"] + per_class["Drone"]["FP"],
        },
        "per_class": per_class,
    }


def run_oracle_crop(ym, cls_map, items, n_per_class=500, imgsz=640, batch_size=32, device=0, seed=0):
    """Diagnostic: crop a centered square patch around each sampled GT object and resize to 640x640."""
    rng = random.Random(seed)
    gt_pool = {0: [], 1: []}
    for idx, (f, img, gt) in enumerate(items):
        for g in range(len(gt)):
            gt_pool[int(gt[g, 0])].append((idx, gt[g, 1:5]))

    out = {}
    for c in (0, 1):
        pool = gt_pool[c]
        pick = pool if len(pool) <= n_per_class else rng.sample(pool, n_per_class)
        crops, local_gts = [], []
        for idx, box in pick:
            _, img, _ = items[idx]
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            bw, bh = x2 - x1, y2 - y1
            side = int(round(max(64.0, 3.0 * max(bw, bh))))
            side = min(side, 640)
            cx0 = int(round(np.clip(cx - side / 2.0, 0, 640 - side)))
            cy0 = int(round(np.clip(cy - side / 2.0, 0, 640 - side)))
            patch = img[cy0:cy0 + side, cx0:cx0 + side]
            scale = imgsz / float(side)
            crops.append(cv2.resize(patch, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR))
            local_gts.append(np.array([(x1 - cx0) * scale, (y1 - cy0) * scale,
                                       (x2 - cx0) * scale, (y2 - cy0) * scale], np.float32))

        hit_iou50_c25 = 0
        hit_iou50_c05 = 0
        hit_iou10_c05 = 0
        wrong_cls_iou50_c05 = 0
        for s in range(0, len(crops), batch_size):
            batch = crops[s:s + batch_size]
            res = ym.predict(batch, imgsz=imgsz, conf=0.05, iou=0.6, max_det=100,
                             device=device, agnostic_nms=False, verbose=False, stream=False)
            for k, r in enumerate(res):
                gtb = local_gts[s + k][None, :]
                b = r.boxes
                if b is None or len(b) == 0:
                    continue
                xyxy = b.xyxy.cpu().numpy()
                conf = b.conf.cpu().numpy()
                cls = np.array([cls_map[int(cl)] for cl in b.cls.cpu().numpy()])
                iou = E.box_iou(xyxy, gtb)[:, 0]
                mc = cls == c
                mw = cls != c
                if (mc & (conf >= 0.25) & (iou >= 0.5)).any():
                    hit_iou50_c25 += 1
                if (mc & (conf >= 0.05) & (iou >= 0.5)).any():
                    hit_iou50_c05 += 1
                if (mc & (conf >= 0.05) & (iou >= 0.1)).any():
                    hit_iou10_c05 += 1
                if (mw & (conf >= 0.05) & (iou >= 0.5)).any():
                    wrong_cls_iou50_c05 += 1
        n = len(pick)
        out[CLASS_NAMES[c]] = {
            "n_sampled": n,
            "recall_iou50_conf25": 100.0 * hit_iou50_c25 / n,
            "recall_iou50_conf05": 100.0 * hit_iou50_c05 / n,
            "recall_iou10_conf05": 100.0 * hit_iou10_c05 / n,
            "wrong_class_iou50_conf05": 100.0 * wrong_cls_iou50_c05 / n,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="D:/PROGRAMMING/dr shimaa/External_birdrone/images")
    ap.add_argument("--labels", default="D:/PROGRAMMING/dr shimaa/External_birdrone/labels")
    ap.add_argument("--grids", nargs="+", default=["1x1", "2x2", "3x3", "4x4"], choices=list(GRID_SPECS))
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--oracle-n", type=int, default=500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="runs/external_tiled")
    args = ap.parse_args()

    from ultralytics import YOLO
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ydev = int(args.device) if args.device.isdigit() else args.device

    print(f"Loading external images from {args.images}...", flush=True)
    items = load_images_and_gt(args.images, args.labels, 640)
    print(f"Loaded {len(items)} images.", flush=True)

    summary = {"grids": {}, "oracle": {}}
    name_to_idx = {n.lower(): i for i, n in enumerate(CLASS_NAMES)}

    for label, ckpt in DEFAULT_MODELS:
        print(f"\n=== Model: {label} ({ckpt}) ===", flush=True)
        ym = YOLO(ckpt)
        cls_map = {int(k): name_to_idx[str(v).lower()] for k, v in ym.names.items()}
        summary["grids"][label] = {}
        for g in args.grids:
            res = run_tiled_for_model(ym, cls_map, items, g, batch_size=args.batch, device=ydev)
            summary["grids"][label][g] = res
            o, b, d = res["overall"], res["per_class"]["Bird"], res["per_class"]["Drone"]
            print(f"  {g} ({res['zoom']:.2f}x, {res['elapsed_s']}s): "
                  f"mAP50={100*o['mAP50']:.1f}% mAP50-95={100*o['mAP50_95']:.1f}% | "
                  f"Bird AP50={100*b['AP50']:.1f}% R@0.25={100*b['R']:.1f}% | "
                  f"Drone AP50={100*d['AP50']:.1f}% R@0.25={100*d['R']:.1f}% | FP={o['FP_025']}", flush=True)
        if args.oracle:
            ores = run_oracle_crop(ym, cls_map, items, n_per_class=args.oracle_n, batch_size=args.batch, device=ydev)
            summary["oracle"][label] = ores
            for cn in ("Bird", "Drone"):
                r = ores[cn]
                print(f"  oracle {cn} (n={r['n_sampled']}): "
                      f"R(IoU>=0.5,c>=0.25)={r['recall_iou50_conf25']:.1f}% "
                      f"R(IoU>=0.5,c>=0.05)={r['recall_iou50_conf05']:.1f}% "
                      f"R(IoU>=0.1,c>=0.05)={r['recall_iou10_conf05']:.1f}% "
                      f"wrong_cls={r['wrong_class_iou50_conf05']:.1f}%", flush=True)

    out_json = out_dir / "results.json"
    json.dump(summary, open(out_json, "w"), indent=2)

    lines = [
        "## Tiled inference on External_birdrone (Kaggle-trained models, no retraining)",
        "",
        "| Model | Grid | Zoom | mAP50 | mAP50-95 | Bird AP50 | Drone AP50 | Bird R@0.25 | Drone R@0.25 | Bird R>=32 | FP@0.25 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, gdict in summary["grids"].items():
        for g, res in gdict.items():
            o, b, d = res["overall"], res["per_class"]["Bird"], res["per_class"]["Drone"]
            lines.append(
                f"| {label} | {g} | {res['zoom']:.2f}x | {100*o['mAP50']:.1f} | {100*o['mAP50_95']:.1f} | "
                f"{100*b['AP50']:.1f} | {100*d['AP50']:.1f} | {100*b['R']:.1f} | {100*d['R']:.1f} | "
                f"{100*b['R_ge32']:.1f} | {o['FP_025']} |"
            )
    if summary["oracle"]:
        lines += [
            "",
            "## Diagnostic: GT-centered crop recall (patch = max(64, 3*max_side), resized to 640x640)",
            "",
            "| Model | Class | Sampled | R (IoU>=0.5, conf>=0.25) | R (IoU>=0.5, conf>=0.05) | R (IoU>=0.1, conf>=0.05) | Wrong class (IoU>=0.5, c>=0.05) |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, odict in summary["oracle"].items():
            for cn in ("Bird", "Drone"):
                r = odict[cn]
                lines.append(
                    f"| {label} | {cn} | {r['n_sampled']} | {r['recall_iou50_conf25']:.1f} | "
                    f"{r['recall_iou50_conf05']:.1f} | {r['recall_iou10_conf05']:.1f} | {r['wrong_class_iou50_conf05']:.1f} |"
                )
    out_md = out_dir / "EXTERNAL_TILED.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
