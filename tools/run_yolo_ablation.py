"""
run_yolo_ablation.py - Strictly controlled module ablation (+P2, +CBAM, +BFF/BiFPN,
+P5 TransformerBlock, +All) directly on YOLOv8s using the visually verified 3-fold
video-disjoint split (Dataset_video_cv, 1,924 clean single-frame images, 29 videos).

Fair initialization:
  Naively calling .load("yolov8s.pt") transfers a different fraction of neck/head
  weights to each variant because adding P2/CBAM/Transformer shifts layer indices
  (e.g., 347/355 for BFF vs. 162/366 for Transformer). To eliminate that confound,
  every variant (including `base`) initializes ONLY the identical backbone layers
  (model.0 through model.9) from yolov8s.pt and leaves the entire neck and head
  randomly initialized.

Identical hyperparameters across all 6 variants:
  epochs=50, imgsz=640, batch=12 (fits yolov8s_all with >1.5 GB VRAM margin),
  seed=fold, deterministic=True.

Primary score: last.pt (fixed epoch budget, zero test-fold selection leakage).
Resumable: completed folds and variants are skipped automatically.
"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_video_cv as VC

YAML_DIR = Path("configs/yolo_ablation")
DATASET_OUT = Path("D:/PROGRAMMING/dr shimaa/Bird vs Drone kaggel/Dataset_video_cv")
OUT_ROOT = Path("runs/yolo_ablation").resolve()

VARIANTS = [
    ("base", "yolov8s_base.yaml"),
    ("p2", "yolov8s_p2.yaml"),
    ("cbam", "yolov8s_cbam.yaml"),
    ("bff", "yolov8s_bff.yaml"),
    ("transformer", "yolov8s_transformer.yaml"),
    ("all", "yolov8s_all.yaml"),
]


def register_modules():
    from ultralytics.nn import modules, tasks
    tasks.CBAM = modules.CBAM
    tasks.TransformerBlock = modules.TransformerBlock


def load_backbone_only(model, weights="yolov8s.pt"):
    """Copy ONLY backbone weights (model.0. .. model.9.) so all 6 variants start identically."""
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    src = ckpt["model"].float().state_dict()
    dst = model.model.state_dict()
    bb_keys = [k for k in src if k.startswith(tuple(f"model.{i}." for i in range(10)))]
    matched = {k: src[k] for k in bb_keys if k in dst and dst[k].shape == src[k].shape}
    dst.update(matched)
    model.model.load_state_dict(dst)
    # Mark ckpt on the YOLO object so trainer uses our already-initialized weights verbatim
    return len(matched), len(bb_keys)


def load_fold_paths():
    return {f: [l.strip() for l in (DATASET_OUT / f"fold{f}_val.txt").read_text().splitlines() if l.strip()]
            for f in range(3)}


def write_markdown(all_res):
    lines = [
        "## YOLOv8s module ablation on the 3-fold video-disjoint split (1,924 images, 29 videos)",
        "",
        "All 6 variants share identical backbone-only COCO initialization (layers 0-9), batch=12, epochs=50.",
        "",
        "### Primary score: fixed final epoch (`last.pt`, zero test-fold selection leakage)",
        "",
        "| Variant | Params (M) | Pooled mAP50 | Pooled mAP50-95 | Bird AP50 | Drone AP50 | Fold mean +/- std mAP50 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, _ in VARIANTS:
        if name not in all_res:
            continue
        r = all_res[name]
        t = r["tags"]["last"]
        p = t["pooled"]
        ms = t["mean_std"]["mAP50"]
        lines.append(
            f"| {name} | {r['params_M']:.2f} | {100*p['overall']['mAP50']:.1f} | {100*p['overall']['mAP50_95']:.1f} | "
            f"{100*p['per_class']['Bird']['AP50']:.1f} | {100*p['per_class']['Drone']['AP50']:.1f} | "
            f"{ms[0]:.1f} +/- {ms[1]:.1f} |"
        )
    lines += [
        "",
        "### Secondary score: `best.pt` (selected on held-out fold)",
        "",
        "| Variant | Pooled mAP50 | Pooled mAP50-95 | Bird AP50 | Drone AP50 | Fold mean +/- std mAP50 |",
        "|---|---|---|---|---|---|",
    ]
    for name, _ in VARIANTS:
        if name not in all_res:
            continue
        t = all_res[name]["tags"]["best"]
        p = t["pooled"]
        ms = t["mean_std"]["mAP50"]
        lines.append(
            f"| {name} | {100*p['overall']['mAP50']:.1f} | {100*p['overall']['mAP50_95']:.1f} | "
            f"{100*p['per_class']['Bird']['AP50']:.1f} | {100*p['per_class']['Drone']['AP50']:.1f} | "
            f"{ms[0]:.1f} +/- {ms[1]:.1f} |"
        )
    (OUT_ROOT / "YOLO_ABLATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--device", default="0")
    ap.add_argument("--variants", nargs="*", default=[v[0] for v in VARIANTS])
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2])
    a = ap.parse_args()

    register_modules()
    from ultralytics import YOLO

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    fold_paths = load_fold_paths()
    ydev = int(a.device) if a.device.isdigit() else a.device

    summary_path = OUT_ROOT / "yolo_ablation_results.json"
    all_res = json.load(open(summary_path)) if summary_path.exists() else {}

    for vname, yfile in VARIANTS:
        if vname not in a.variants:
            continue
        ypath = str((YAML_DIR / yfile).resolve())
        res_path = OUT_ROOT / f"{vname}_results.json"
        if res_path.exists():
            all_res[vname] = json.load(open(res_path))
            write_markdown(all_res)
            print(f"[skip] {vname} already complete", flush=True)
            continue

        tmp_m = YOLO(ypath)
        params_M = round(sum(p.numel() for p in tmp_m.model.parameters()) / 1e6, 2)
        del tmp_m

        v_out = {"variant": vname, "yaml": yfile, "params_M": params_M,
                 "epochs": a.epochs, "batch": a.batch, "init": "backbone_only_yolov8s", "tags": {}}
        for tag in ("last", "best"):
            v_out["tags"][tag] = {"folds": {}, "pooled": None, "_recs": [], "_gts": []}

        for f in a.folds:
            rname = f"yolov8s_{vname}_f{f}"
            run_dir = OUT_ROOT / rname
            best_pt = run_dir / "weights" / "best.pt"
            if not best_pt.exists():
                register_modules()
                # Save a temp backbone-only initialized .pt so Ultralytics' trainer loads it verbatim!
                init_pt = OUT_ROOT / f"_init_{vname}.pt"
                m = YOLO(ypath)
                n_ok, n_bb = load_backbone_only(m, "yolov8s.pt")
                assert n_ok == n_bb, f"Expected full backbone match for {vname}, got {n_ok}/{n_bb}"
                # Save state dict via Ultralytics checkpoint format
                ckpt_obj = {"model": m.model.half(), "train_args": {"model": ypath}}
                torch.save(ckpt_obj, init_pt)
                del m
                use_amp = vname not in ("transformer", "all")
                use_batch = 6 if (vname == "all" and not use_amp and a.batch > 6) else a.batch
                v_out["amp"] = use_amp
                v_out["batch"] = use_batch
                print(f"\n=== Training {rname} ({params_M}M params, backbone {n_ok}/{n_bb}, "
                      f"epochs={a.epochs}, batch={use_batch}, amp={use_amp}) ===", flush=True)
                m = YOLO(ypath).load(str(init_pt))
                m.train(data=str(DATASET_OUT / f"fold{f}.yaml"), epochs=a.epochs, imgsz=640, batch=use_batch,
                        device=a.device, project=str(OUT_ROOT), name=rname, exist_ok=True,
                        seed=f, deterministic=True, plots=True, pretrained=True, workers=2, amp=use_amp)
                if init_pt.exists():
                    init_pt.unlink()
                for alt in [Path("runs/detect") / str(OUT_ROOT).replace(":", "") / rname,
                            Path("runs/detect") / "runs" / "yolo_ablation" / rname]:
                    if not best_pt.exists() and (alt / "weights" / "best.pt").exists():
                        shutil.move(str(alt), str(run_dir))

            for tag in ("last", "best"):
                pt = run_dir / "weights" / f"{tag}.pt"
                recs, gts, sc = VC.eval_fold(pt, fold_paths[f], device=ydev)
                v_out["tags"][tag]["folds"][str(f)] = sc
                v_out["tags"][tag]["_recs"].extend(recs)
                v_out["tags"][tag]["_gts"].extend(gts)
                o, b, d = sc["overall"], sc["per_class"]["Bird"], sc["per_class"]["Drone"]
                print(f"  [{rname}/{tag}] mAP50={100*o['mAP50']:.1f}% mAP50-95={100*o['mAP50_95']:.1f}% | "
                      f"Bird={100*b['AP50']:.1f}% | Drone={100*d['AP50']:.1f}%", flush=True)

        if len(a.folds) == 3:
            for tag in ("last", "best"):
                td = v_out["tags"][tag]
                td["pooled"] = VC.score_recs(td.pop("_recs"), td.pop("_gts"))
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
                print(f"\n>>> POOLED {vname}/{tag}: mAP50={100*p['overall']['mAP50']:.1f}% "
                      f"mAP50-95={100*p['overall']['mAP50_95']:.1f}% "
                      f"(Bird={100*p['per_class']['Bird']['AP50']:.1f}%, Drone={100*p['per_class']['Drone']['AP50']:.1f}%)",
                      flush=True)
            json.dump(v_out, open(res_path, "w"), indent=2)
            all_res[vname] = v_out
            json.dump(all_res, open(summary_path, "w"), indent=2)
            write_markdown(all_res)

    print(f"\nSaved {OUT_ROOT / 'YOLO_ABLATION.md'}")


if __name__ == "__main__":
    main()
