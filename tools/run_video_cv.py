"""
run_video_cv.py - Build a visually verified, 100% video-disjoint 3-fold cross-validation
benchmark from the 1,924 clean single-frame images (test/BT, test/DT, valid/DV),
train YOLOv8s (COCO-pretrained, 50 epochs) on each fold, and evaluate strictly
out-of-fold using evaluate_v2.py's exact matching and Ultralytics-style 101-point AP.

Uses last.pt (fixed epoch budget, zero test-fold selection leakage) as the primary
leakage-free score, and also logs best.pt and per-fold mean +/- std.
"""
import argparse, csv, json, os, shutil, sys
from pathlib import Path
import cv2, numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_v2 as E

KAGGLE = Path("D:/PROGRAMMING/dr shimaa/Bird vs Drone kaggel/Dataset")
SPLIT_OUT = Path("runs/video_split")
DATASET_OUT = Path("D:/PROGRAMMING/dr shimaa/Bird vs Drone kaggel/Dataset_video_cv")

# Visually verified video groups from bird_shots.jpg and drone_shots.jpg
# Each entry: (group_id, class_id, description, list of (prefix, start_num, end_num))
VIDEO_GROUPS = [
    # 15 bird video groups (BT, 360 images)
    ("B00", 0, "Seagulls/sea (single frame)", [("BT", 1, 1)]),
    ("B01", 0, "Blue fairywren on post", [("BT", 2, 24)]),
    ("B02", 0, "Seagull on roof", [("BT", 25, 58)]),
    ("B03", 0, "Bird on grass", [("BT", 59, 127)]),
    ("B04", 0, "European roller on branch", [("BT", 128, 148)]),
    ("B05", 0, "Duck/goose by reeds", [("BT", 149, 202)]),
    ("B06", 0, "Flying seagulls, blue sky (merged conservatively)", [("BT", 203, 210), ("BT", 279, 316)]),
    ("B07", 0, "Bird silhouette at sunset over dome", [("BT", 211, 232)]),
    ("B08", 0, "Peacock perched on log", [("BT", 233, 247)]),
    ("B09", 0, "Heron on wooden post", [("BT", 248, 258)]),
    ("B10", 0, "Peacock on pebble beach", [("BT", 259, 278)]),
    ("B11", 0, "Kingfisher on branch", [("BT", 317, 337)]),
    ("B12", 0, "Woodpecker at red feeder", [("BT", 338, 351)]),
    ("B13", 0, "Flock of seagulls, overcast sky", [("BT", 353, 353)]),
    ("B14", 0, "Hummingbird at feeder", [("BT", 354, 361)]),
    # 14 drone video groups (DT + matching DV twins locked together, 1,564 images)
    ("D00", 1, "Hand catching drone", [("DT", 1, 1), ("DT", 492, 528), ("DV", 1, 1), ("DV", 968, 1039)]),
    ("D01", 1, "Drone over green field", [("DT", 2, 2)]),
    ("D02", 1, "Drone against clouds", [("DT", 3, 22), ("DV", 2, 39)]),
    ("D03", 1, "Drone at sunset", [("DT", 23, 99), ("DV", 40, 196)]),
    ("D04", 1, "Drone in woods", [("DT", 100, 173), ("DV", 197, 353)]),
    ("D05", 1, "Drone on dirt field", [("DT", 174, 206), ("DV", 354, 415)]),
    ("D06", 1, "White drone by palm trees", [("DT", 207, 266), ("DV", 416, 522)]),
    ("D07", 1, "Drone above woman", [("DT", 267, 321), ("DV", 523, 629)]),
    ("D08", 1, "Drone on beach/riverbank", [("DT", 322, 347), ("DV", 630, 664)]),
    ("D09", 1, "Close-up dark drone", [("DT", 348, 382), ("DV", 665, 725)]),
    ("D10", 1, "Drone in snowy mountains", [("DT", 383, 428), ("DV", 726, 823)]),
    ("D11", 1, "Distant drone behind bare branches", [("DT", 429, 434), ("DV", 824, 846)]),
    ("D12", 1, "Drone in green meadow", [("DT", 435, 453), ("DV", 847, 892)]),
    ("D13", 1, "Indoor blue drone, striped curtain", [("DT", 454, 491), ("DV", 893, 967)]),
]


def convert_label_to_boxes(src_txt, cls_id):
    lines = []
    if not src_txt.exists():
        return lines
    for raw in src_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = raw.split()
        if len(p) < 5:
            continue
        vals = [float(v) for v in p[1:]]
        if len(vals) == 4:
            cx, cy, w, h = vals
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        else:
            xs, ys = vals[0::2], vals[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        x1, x2 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))
        y1, y2 = max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))
        w, h = x2 - x1, y2 - y1
        if w * 640 < 1.0 or h * 640 < 1.0:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def build_folds():
    SPLIT_OUT.mkdir(parents=True, exist_ok=True)
    items = json.load(open(SPLIT_OUT / "single_frame_items.json"))
    # Map (prefix, num) -> item
    import re
    lookup = {}
    for it in items:
        m = re.search(r"\((\d+)\)", it["file"])
        lookup[(it["prefix"], int(m.group(1)))] = it

    assigned = set()
    groups = []
    for gid, cls_id, desc, ranges in VIDEO_GROUPS:
        members = []
        for pref, a, b in ranges:
            for num in range(a, b + 1):
                key = (pref, num)
                if key in lookup:
                    members.append(lookup[key])
                    assigned.add(key)
        groups.append({"id": gid, "cls": cls_id, "desc": desc, "n": len(members), "members": members})

    missing = set(lookup.keys()) - assigned
    assert not missing, f"Unassigned images: {sorted(missing)}"

    # Greedy largest-first balancing per class into 3 folds
    fold_counts = [{0: 0, 1: 0} for _ in range(3)]
    for cls_id in (0, 1):
        sub = sorted([g for g in groups if g["cls"] == cls_id], key=lambda g: -g["n"])
        for g in sub:
            f = min(range(3), key=lambda k: fold_counts[k][cls_id])
            g["fold"] = f
            fold_counts[f][cls_id] += g["n"]

    print("=== 3-Fold Video-Disjoint Split Summary ===")
    for f in range(3):
        fg = [g for g in groups if g["fold"] == f]
        print(f"  Fold {f}: bird={fold_counts[f][0]} ({sum(g['cls']==0 for g in fg)} videos) "
              f"| drone={fold_counts[f][1]} ({sum(g['cls']==1 for g in fg)} videos) "
              f"| total={fold_counts[f][0]+fold_counts[f][1]}")
        print(f"    videos: {[g['id'] for g in fg]}")

    # Write clean dataset images/labels + manifest CSV + fold txt lists + YAMLs
    img_all = DATASET_OUT / "images"
    lbl_all = DATASET_OUT / "labels"
    img_all.mkdir(parents=True, exist_ok=True)
    lbl_all.mkdir(parents=True, exist_ok=True)

    fold_paths = {0: [], 1: [], 2: []}
    manifest_rows = []
    for g in groups:
        for it in g["members"]:
            safe_name = f"{g['id']}_{it['file'].replace(' ', '_')}"
            dst_im = img_all / safe_name
            dst_lb = lbl_all / (Path(safe_name).stem + ".txt")
            if not dst_im.exists():
                shutil.copy2(it["img_path"], dst_im)
            if not dst_lb.exists():
                box_lines = convert_label_to_boxes(Path(it["lbl_path"]), g["cls"])
                dst_lb.write_text("\n".join(box_lines) + "\n", encoding="utf-8")
            fold_paths[g["fold"]].append(str(dst_im).replace("\\", "/"))
            manifest_rows.append({
                "fold": g["fold"], "video_group": g["id"], "class": "Bird" if g["cls"] == 0 else "Drone",
                "orig_split": it["split"], "orig_file": it["file"], "new_file": safe_name,
                "description": g["desc"],
            })

    with open(SPLIT_OUT / "video_split_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest_rows[0]))
        w.writeheader()
        w.writerows(manifest_rows)

    yamls = []
    for f in range(3):
        tr = [p for k in range(3) if k != f for p in fold_paths[k]]
        va = fold_paths[f]
        tr_txt = DATASET_OUT / f"fold{f}_train.txt"
        va_txt = DATASET_OUT / f"fold{f}_val.txt"
        tr_txt.write_text("\n".join(sorted(tr)) + "\n", encoding="utf-8")
        va_txt.write_text("\n".join(sorted(va)) + "\n", encoding="utf-8")
        ym = DATASET_OUT / f"fold{f}.yaml"
        ym.write_text(
            f"train: \"{str(tr_txt).replace(chr(92), '/')}\"\n"
            f"val: \"{str(va_txt).replace(chr(92), '/')}\"\n"
            f"nc: 2\nnames:\n  0: Bird\n  1: Drone\n",
            encoding="utf-8",
        )
        yamls.append(ym)

    summary = {"fold_counts": fold_counts,
               "videos": [{k: v for k, v in g.items() if k != "members"} for g in groups]}
    json.dump(summary, open(SPLIT_OUT / "video_split_summary.json", "w"), indent=2)
    return yamls, fold_paths


def score_recs(recs, gts, op_conf=0.25):
    conf = np.array([r[2] for r in recs]) if recs else np.zeros(0)
    dcls = np.array([r[1] for r in recs]) if recs else np.zeros(0, int)
    TP = np.array([r[3] for r in recs]).reshape(-1, len(E.IOU_THRS)) if recs else np.zeros((0, len(E.IOU_THRS)), bool)
    gcls = np.array([g[1] for g in gts])
    pc = {}
    ap50s, ap5095s = [], []
    for c in range(2):
        m = dcls == c
        ngt = int((gcls == c).sum())
        a50, _, _ = E.ap_from(TP[m, 0], conf[m], ngt)
        aall = [E.ap_from(TP[m, t], conf[m], ngt)[0] for t in range(len(E.IOU_THRS))]
        a5095 = float(np.mean(aall))
        mo = m & (conf >= op_conf)
        tpn = int(TP[mo, 0].sum())
        fpn = int(mo.sum() - tpn)
        P = tpn / max(tpn + fpn, 1)
        R = tpn / max(ngt, 1)
        pc[E.CLASS_NAMES[c]] = {"AP50": a50, "AP50_95": a5095, "P": P, "R": R,
                                "TP": tpn, "FP": fpn, "FN": ngt - tpn, "n_gt": ngt}
        ap50s.append(a50)
        ap5095s.append(a5095)
    return {"overall": {"mAP50": float(np.mean(ap50s)), "mAP50_95": float(np.mean(ap5095s)),
                        "FP_025": pc["Bird"]["FP"] + pc["Drone"]["FP"]},
            "per_class": pc}


def eval_fold(ckpt_path, img_paths, device=0, batch_size=16):
    from ultralytics import YOLO
    ym = YOLO(str(ckpt_path))
    name_to_idx = {n.lower(): i for i, n in enumerate(E.CLASS_NAMES)}
    cls_map = {int(k): name_to_idx[str(v).lower()] for k, v in ym.names.items()}
    recs, gts = [], []
    imgs, all_gt = [], []
    for p in img_paths:
        im = cv2.imread(p)
        h0, w0 = im.shape[:2]
        img, s, left, top = E.letterbox(im, 640)
        stem = Path(p).stem
        lbl = DATASET_OUT / "labels" / (stem + ".txt")
        # Class is encoded directly in stem prefix B.. -> 0, D.. -> 1
        gt = E.load_gt(str(lbl), stem, w0, h0, s, left, top)
        imgs.append(img)
        all_gt.append(gt)
    for s in range(0, len(imgs), batch_size):
        batch = imgs[s:s + batch_size]
        res = ym.predict(batch, imgsz=640, conf=0.001, iou=0.6, max_det=300,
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
            tp, _ = E.match_image(det, gt)
            for j in range(len(det)):
                recs.append((Path(img_paths[idx]).name, int(det[j, 5]), float(det[j, 4]), tp[j]))
            for g in range(len(gt)):
                gts.append((Path(img_paths[idx]).name, int(gt[g, 0])))
    return recs, gts, score_recs(recs, gts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--scratch", action="store_true")
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--prefix", default="yolov8s-videocv")
    a = ap.parse_args()

    yamls, fold_paths = build_folds()
    if a.prep_only:
        return

    from ultralytics import YOLO
    out_root = Path("runs/video_cv").resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    ydev = int(a.device) if a.device.isdigit() else a.device

    results = {"prefix": a.prefix, "epochs": a.epochs, "scratch": a.scratch, "tags": {}}
    for tag in ("last", "best"):
        results["tags"][tag] = {"folds": {}, "pooled": None, "_recs": [], "_gts": []}

    for f in range(3):
        name = f"{a.prefix}_f{f}"
        run_dir = out_root / name
        best_pt = run_dir / "weights" / "best.pt"
        if not best_pt.exists():
            print(f"\n=== Training {name} (epochs={a.epochs}, scratch={a.scratch}) ===", flush=True)
            m = YOLO("yolov8s.yaml" if a.scratch else "yolov8s.pt")
            m.train(data=str(yamls[f]), epochs=a.epochs, imgsz=640, batch=a.batch, device=a.device,
                    project=str(out_root), name=name, exist_ok=True, seed=f, deterministic=True,
                    plots=True, pretrained=not a.scratch)
            for alt in [Path("runs/detect") / str(out_root).replace(":", "") / name,
                        Path("runs/detect") / "runs" / "video_cv" / name]:
                if not best_pt.exists() and (alt / "weights" / "best.pt").exists():
                    shutil.move(str(alt), str(run_dir))

        for tag in ("last", "best"):
            pt = run_dir / "weights" / f"{tag}.pt"
            recs, gts, sc = eval_fold(pt, fold_paths[f], device=ydev)
            results["tags"][tag]["folds"][str(f)] = sc
            results["tags"][tag]["_recs"].extend(recs)
            results["tags"][tag]["_gts"].extend(gts)
            o, b, d = sc["overall"], sc["per_class"]["Bird"], sc["per_class"]["Drone"]
            print(f"  [{name}/{tag}] mAP50={100*o['mAP50']:.1f}% mAP50-95={100*o['mAP50_95']:.1f}% | "
                  f"Bird AP50={100*b['AP50']:.1f}% R={100*b['R']:.1f}% | "
                  f"Drone AP50={100*d['AP50']:.1f}% R={100*d['R']:.1f}%", flush=True)

    for tag in ("last", "best"):
        td = results["tags"][tag]
        td["pooled"] = score_recs(td.pop("_recs"), td.pop("_gts"))
        fvals = list(td["folds"].values())
        td["mean_std"] = {
            "mAP50": [round(100 * np.mean([x["overall"]["mAP50"] for x in fvals]), 2),
                      round(100 * np.std([x["overall"]["mAP50"] for x in fvals], ddof=1), 2)],
            "mAP50_95": [round(100 * np.mean([x["overall"]["mAP50_95"] for x in fvals]), 2),
                         round(100 * np.std([x["overall"]["mAP50_95"] for x in fvals], ddof=1), 2)],
            "Bird_AP50": [round(100 * np.mean([x["per_class"]["Bird"]["AP50"] for x in fvals]), 2),
                          round(100 * np.std([x["per_class"]["Bird"]["AP50"] for x in fvals], ddof=1), 2)],
            "Drone_AP50": [round(100 * np.mean([x["per_class"]["Drone"]["AP50"] for x in fvals]), 2),
                           round(100 * np.std([x["per_class"]["Drone"]["AP50"] for x in fvals], ddof=1), 2)],
        }
        p = td["pooled"]
        print(f"\n>>> POOLED OUT-OF-FOLD ({a.prefix}/{tag}, 1,924 images, 29 videos):")
        print(f"    Pooled:   mAP50={100*p['overall']['mAP50']:.1f}% mAP50-95={100*p['overall']['mAP50_95']:.1f}% | "
              f"Bird AP50={100*p['per_class']['Bird']['AP50']:.1f}% (R={100*p['per_class']['Bird']['R']:.1f}%) | "
              f"Drone AP50={100*p['per_class']['Drone']['AP50']:.1f}% (R={100*p['per_class']['Drone']['R']:.1f}%)")
        ms = td["mean_std"]
        print(f"    Fold avg: mAP50={ms['mAP50'][0]:.1f} +/- {ms['mAP50'][1]:.1f}% | "
              f"mAP50-95={ms['mAP50_95'][0]:.1f} +/- {ms['mAP50_95'][1]:.1f}% | "
              f"Bird={ms['Bird_AP50'][0]:.1f} +/- {ms['Bird_AP50'][1]:.1f}% | "
              f"Drone={ms['Drone_AP50'][0]:.1f} +/- {ms['Drone_AP50'][1]:.1f}%")

    json.dump(results, open(out_root / f"{a.prefix}_results.json", "w"), indent=2)
    print(f"Saved {out_root / f'{a.prefix}_results.json'}")


if __name__ == "__main__":
    main()
