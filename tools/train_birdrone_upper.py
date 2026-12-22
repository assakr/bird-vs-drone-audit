"""
train_birdrone_upper.py - Train YOLOv8s on Roboflow birdrone v10 train split as an
in-domain upper bound on External_birdrone (valid split).

Also breaks down valid-split drone recall into:
  - interleaved frames: 6-digit frame ID inside train's [1088, 1744] range
  - outside frames:     6-digit frame ID outside [1088, 1744] (and within +/-5 check)

Saves both best.pt (selected on valid) and last.pt (no checkpoint selection on valid),
and scores both with tools/evaluate_v2.py on External_birdrone.
"""
import argparse, json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent
sys.path.insert(0, str(HERE))
import evaluate_v2 as E


def analyze_frame_split(per_image_path, tr_min=1088, tr_max=1744, conf_thr=0.25):
    data = json.load(open(per_image_path))
    groups = {"drone_all": [0, 0], "drone_in_range": [0, 0], "drone_outside_range": [0, 0],
              "drone_gt32": [0, 0], "bird_all": [0, 0], "bird_ge32": [0, 0]}
    for im in data:
        f = im["file"]
        g = np.array(im["gt"], float).reshape(-1, 5)
        d = np.array(im["det"], float).reshape(-1, 6)
        m = re.match(r"^D_valid_(\d{6})_jpg\.rf\.", f)
        in_range = (m is not None) and (tr_min <= int(m.group(1)) <= tr_max)
        for c, prefix in [(0, "bird"), (1, "drone")]:
            gc = g[g[:, 0] == c]
            if len(gc) == 0:
                continue
            dc = d[(d[:, 5] == c) & (d[:, 4] >= conf_thr)]
            hit = np.zeros(len(gc), bool)
            if len(dc):
                iou = E.box_iou(dc[:, :4], gc[:, 1:5])
                used = np.zeros(len(gc), bool)
                for k in np.argsort(-dc[:, 4]):
                    cand = np.where((iou[k] >= 0.5) & ~used)[0]
                    if len(cand):
                        j = cand[np.argmax(iou[k, cand])]
                        used[j] = True
                hit = used
            area = (gc[:, 3] - gc[:, 1]) * (gc[:, 4] - gc[:, 2])
            ge32 = area >= 32 * 32
            groups[f"{prefix}_all"][0] += int(hit.sum())
            groups[f"{prefix}_all"][1] += len(gc)
            if c == 0:
                groups["bird_ge32"][0] += int((hit & ge32).sum())
                groups["bird_ge32"][1] += int(ge32.sum())
            else:
                groups["drone_gt32"][0] += int((hit & ge32).sum())
                groups["drone_gt32"][1] += int(ge32.sum())
                key = "drone_in_range" if in_range else "drone_outside_range"
                groups[key][0] += int(hit.sum())
                groups[key][1] += len(gc)
    out = {}
    for k, (h, n) in groups.items():
        out[k] = {"hits": h, "n_gt": n, "recall_pct": round(100.0 * h / max(n, 1), 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/data_birdrone.yaml")
    ap.add_argument("--ext-images", default="D:/PROGRAMMING/dr shimaa/External_birdrone/images")
    ap.add_argument("--ext-labels", default="D:/PROGRAMMING/dr shimaa/External_birdrone/labels")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="yolov8s-birdrone")
    ap.add_argument("--scratch", action="store_true")
    a = ap.parse_args()

    from ultralytics import YOLO
    out = Path("runs/baselines").resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_dir = out / a.name
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"

    if not best_pt.exists():
        m = YOLO("yolov8s.yaml" if a.scratch else "yolov8s.pt")
        m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                project=str(out), name=a.name, exist_ok=True, seed=a.seed, deterministic=True,
                plots=True, pretrained=not a.scratch)
        for alt in [Path("runs/detect") / str(out).replace(":", "") / a.name,
                    Path("runs/detect") / "runs" / "baselines" / a.name]:
            if not best_pt.exists() and (alt / "weights" / "best.pt").exists():
                shutil.move(str(alt), str(run_dir))

    summary = {"run": a.name, "epochs": a.epochs, "scratch": a.scratch, "evals": {}}
    for tag, pt in [("best", best_pt), ("last", last_pt)]:
        if not pt.exists():
            continue
        eval_out = out / f"{a.name}_{tag}_evalv2"
        if not (eval_out / "eval_v2.json").exists():
            cmd = [sys.executable, str(HERE / "evaluate_v2.py"), "--yolo",
                   "--checkpoint", str(pt), "--images", a.ext_images, "--labels", a.ext_labels,
                   "--out", str(eval_out), "--device", "cuda"]
            subprocess.check_call(cmd)
        ev = json.load(open(eval_out / "eval_v2.json"))
        bd = analyze_frame_split(eval_out / "per_image.json")
        summary["evals"][tag] = {
            "overall": ev["overall"], "per_class": ev["per_class"],
            "frame_breakdown": bd,
        }
        o, b, d = ev["overall"], ev["per_class"]["Bird"], ev["per_class"]["Drone"]
        print(f"\n[{a.name} / {tag}] mAP50={100*o['mAP50']:.1f}% mAP50-95={100*o['mAP50_95']:.1f}% | "
              f"Bird AP50={100*b['AP50']:.1f}% R={100*b['R']:.1f}% | "
              f"Drone AP50={100*d['AP50']:.1f}% R={100*d['R']:.1f}% | "
              f"Drone in[1088,1744]={bd['drone_in_range']['recall_pct']:.1f}% (n={bd['drone_in_range']['n_gt']}) | "
              f"Drone out={bd['drone_outside_range']['recall_pct']:.1f}% (n={bd['drone_outside_range']['n_gt']})")

    json.dump(summary, open(out / f"{a.name}_summary.json", "w"), indent=2)
    print(f"Saved {out / f'{a.name}_summary.json'}")


if __name__ == "__main__":
    main()
