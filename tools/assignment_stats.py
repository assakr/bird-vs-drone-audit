"""assignment_stats.py - how many positive cells each assignment rule gives each object.

Runs the target-assignment code of losses/yolo_loss.py (no model, no training) on the
un-augmented labels of one split and reports, for every rule and pyramid level:
  * positive cells per object (mean), and the share of objects assigned to that level,
  * positives as a share of all cells (positive-to-negative balance),
  * the same split by class (bird / drone).

Rules compared (all on the 4-level P2-P5 grid of the full model, 640 x 640 input):
  original : one centre cell on every level            (A6, configs/A6_full_wiou.yaml)
  A7       : scale gating + several cells              (configs/A7_full_wiou_scaleaware.yaml)
  C3       : several cells on every level, no gating   (configs/C3_sa_all_levels.yaml)
  C2       : scale gating + one centre cell            (configs/C2_sa_single_cell.yaml)

  python tools/assignment_stats.py --labels "D:/PROGRAMMING/dr shimaa/Bird vs Drone kaggel/Dataset_clean/train/labels"

Output: runs/assignment_stats.json and runs/ASSIGNMENT_STATS.md
Augmentation (mosaic, scaling, tiling) changes object sizes during training, so these
numbers describe the assignment of the stored images, not of every training batch.
"""
import argparse, json, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from losses.yolo_loss import YOLOLoss  # noqa: E402

RES = 640
STRIDES = [4, 8, 16, 32]
LEVELS = ["P2", "P3", "P4", "P5"]
GATED = [[0, 64], [32, 128], [96, 256], [192, 100000]]
ALL = [[0, 100000]] * 4
RULES = {
    "original": dict(assigner="center"),
    "A7": dict(assigner="scale_aware", center_radius=2.5, level_ranges=GATED),
    "C3": dict(assigner="scale_aware", center_radius=2.5, level_ranges=ALL),
    "C2": dict(assigner="scale_aware", center_radius=0.0, level_ranges=GATED),
}


def load_targets(label_dir, limit=None):
    rows, files = [], sorted(Path(label_dir).glob("*.txt"))
    if limit:
        files = files[:limit]
    for i, f in enumerate(files):
        for line in f.read_text().split("\n"):
            p = line.split()
            if len(p) == 5:   # clean split stores boxes: cls cx cy w h (normalised)
                rows.append([i, float(p[0])] + [float(v) for v in p[1:]])
    return torch.tensor(rows, dtype=torch.float32), len(files)


def build(rule):
    loss = dict(rule); cfg = {"model": {"num_classes": 2, "center_decode": "linear"}, "loss": loss}
    return YOLOLoss(cfg)


def assign(crit, rule, tg, level):
    g = RES // STRIDES[level]
    if rule["assigner"] == "center":
        b, cell, cls, _ = crit._assign_targets(tg, g, STRIDES[level], RES)
        key = torch.unique(b * g * g + cell)          # a cell shared by two objects is one positive
        return key.numel(), cls, b, cell
    b, cell, cls, _ = crit._assign_scale_aware(tg, g, STRIDES[level], RES, rule["level_ranges"][level])
    return b.numel(), cls, b, cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--chunk", type=int, default=2000, help="images per batch")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "runs"))
    a = ap.parse_args()
    T, n_img = load_targets(a.labels, a.limit)
    n_obj = {c: int((T[:, 1] == c).sum()) for c in (0, 1)}
    print(f"{n_img} images, {len(T)} objects (bird {n_obj[0]}, drone {n_obj[1]})")
    out = {"images": n_img, "objects": len(T), "objects_by_class": n_obj, "rules": {}}
    for name, rule in RULES.items():
        crit = build(rule); res = {}
        for lv in range(4):
            g = RES // STRIDES[lv]
            pos = 0; pos_cls = {0: 0, 1: 0}; objs_on_level = 0
            for s in range(0, n_img, a.chunk):
                m = (T[:, 0] >= s) & (T[:, 0] < s + a.chunk)
                tg = T[m].clone(); tg[:, 0] -= s
                if len(tg) == 0:
                    continue
                k, cls, b, cell = assign(crit, rule, tg, lv)
                pos += k
                for c in (0, 1):
                    pos_cls[c] += int((cls == c).sum()) if rule["assigner"] != "center" else int((tg[:, 1] == c).sum())
                if rule["assigner"] == "center":
                    objs_on_level += len(tg)
                else:
                    sz = torch.maximum(tg[:, 4], tg[:, 5]) * RES
                    lo, hi = rule["level_ranges"][lv]
                    objs_on_level += int(((sz > lo) & (sz <= hi)).sum())
            cells = n_img * g * g
            res[LEVELS[lv]] = {
                "positives": pos,
                "positives_per_object": pos / len(T),
                "objects_on_level_pct": 100 * objs_on_level / len(T),
                "positives_per_object_on_level": pos / max(objs_on_level, 1),
                "positive_share_of_cells_pct": 100 * pos / cells,
                "neg_per_pos": (cells - pos) / max(pos, 1),
                "per_object_by_class": {("bird", "drone")[c]: pos_cls[c] / max(n_obj[c], 1) for c in (0, 1)},
            }
        tot = sum(v["positives"] for v in res.values())
        res["total"] = {"positives_per_object": tot / len(T),
                        "per_object_by_class": {k: sum(res[L]["per_object_by_class"][k] for L in LEVELS) for k in ("bird", "drone")}}
        out["rules"][name] = res
        print(name, f"{res['total']['positives_per_object']:.1f} positives per object",
              {L: round(res[L]["positives_per_object"], 2) for L in LEVELS})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(a.out) / "assignment_stats.json", "w"), indent=1)
    md = ["| Rule | " + " | ".join(f"{L} pos/obj" for L in LEVELS) + " | Total pos/obj | Bird | Drone | "
          + " | ".join(f"{L} neg:pos" for L in LEVELS) + " |",
          "|---" * 12 + "|"]
    for name, r in out["rules"].items():
        md.append(f"| {name} | " + " | ".join(f"{r[L]['positives_per_object']:.2f}" for L in LEVELS)
                  + f" | {r['total']['positives_per_object']:.1f} | {r['total']['per_object_by_class']['bird']:.1f}"
                  + f" | {r['total']['per_object_by_class']['drone']:.1f} | "
                  + " | ".join(f"{r[L]['neg_per_pos']:.0f}" for L in LEVELS) + " |")
    (Path(a.out) / "ASSIGNMENT_STATS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
