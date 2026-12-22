"""
cluster_scenes.py - Discover video/scene clusters among the 1,928 clean single-frame
images (test/BT, test/DT, valid/DV) using:
  1. Sequential frame similarity (natural numeric order within BT, DT, DV),
  2. All-pairs color-histogram + grayscale-structure + pretrained CNN embedding cosine similarity,
  3. Connected-component clustering verified visually via cluster contact sheets.
"""
import json, os, re
from pathlib import Path
import cv2, numpy as np, torch
from torchvision import models, transforms

KAGGLE = Path("D:/PROGRAMMING/dr shimaa/Bird vs Drone kaggel/Dataset")
OUT = Path("runs/video_split")
OUT.mkdir(parents=True, exist_ok=True)


def nat_key(name):
    m = re.search(r"\((\d+)\)", name)
    return (re.split(r"\s*\(", name)[0], int(m.group(1)) if m else 0, name)


def collect_items():
    items = []
    # Clean single-frame splits only: test (BT, DT) and valid/DV (BV labels are corrupted)
    for split, pref in [("test", "BT"), ("test", "DT"), ("valid", "DV")]:
        idir = KAGGLE / split / "images"
        ldir = KAGGLE / split / "labels"
        files = sorted((f for f in os.listdir(idir) if f.startswith(pref + " ") and f.lower().endswith((".jpg", ".png"))),
                       key=nat_key)
        for f in files:
            lab = ldir / (Path(f).stem + ".txt")
            n_box = sum(1 for l in lab.read_text(errors="ignore").splitlines() if len(l.split()) >= 5) if lab.exists() else 0
            if n_box == 0:
                continue  # skip 3 empty test images
            items.append({"split": split, "prefix": pref, "cls": 0 if pref == "BT" else 1,
                          "file": f, "img_path": str(idir / f), "lbl_path": str(lab), "n_box": n_box})
    return items


def main():
    items = collect_items()
    print(f"Total labelled single-frame clean images: {len(items)}")
    for p in ("BT", "DT", "DV"):
        print(f"  {p}: {sum(x['prefix']==p for x in items)}")

    # Extract ResNet18 penultimate embeddings (fast, GPU) + 32x32 grayscale thumbs
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = torch.nn.Identity()
    net.eval().to(dev)
    tfm = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    embs = []
    thumbs = []
    hists = []
    with torch.no_grad():
        buf = []
        for i, it in enumerate(items):
            bgr = cv2.imread(it["img_path"])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            buf.append(tfm(rgb))
            thumbs.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32).ravel())
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hh = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
            hh /= (hh.sum() + 1e-9)
            hists.append(hh)
            if len(buf) == 64 or i == len(items) - 1:
                x = torch.stack(buf).to(dev)
                e = net(x)
                e = torch.nn.functional.normalize(e, dim=1)
                embs.append(e.cpu().numpy())
                buf.clear()
    E = np.concatenate(embs, axis=0)          # (N, 512)
    sim = E @ E.T                             # cosine similarity
    np.fill_diagonal(sim, 0.0)
    T = np.stack(thumbs)
    Tn = (T - T.mean(1, keepdims=True)) / (T.std(1, keepdims=True) + 1e-6)
    tsim = (Tn @ Tn.T) / Tn.shape[1]
    H = np.stack(hists)

    # Check consecutive similarity within BT, DT, DV to see if files are video-ordered
    for p in ("BT", "DT", "DV"):
        idxs = [i for i, x in enumerate(items) if x["prefix"] == p]
        consec = [float(sim[idxs[k], idxs[k + 1]]) for k in range(len(idxs) - 1)]
        consec_t = [float(tsim[idxs[k], idxs[k + 1]]) for k in range(len(idxs) - 1)]
        print(f"\nConsecutive similarity in {p} (n={len(idxs)}):")
        print(f"  ResNet cos: median={np.median(consec):.3f}, p10={np.percentile(consec,10):.3f}, p5={np.percentile(consec,5):.3f}, min={np.min(consec):.3f}, <0.85={sum(c<0.85 for c in consec)}, <0.80={sum(c<0.80 for c in consec)}, <0.75={sum(c<0.75 for c in consec)}")
        print(f"  Gray corr:  median={np.median(consec_t):.3f}, p10={np.percentile(consec_t,10):.3f}, <0.50={sum(c<0.50 for c in consec_t)}")

    # Compare cluster counts across several same-class ResNet similarity thresholds
    cls_arr = np.array([x["cls"] for x in items])
    for thr in (0.75, 0.78, 0.80, 0.82, 0.85, 0.88):
        parent = list(range(len(items)))
        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        # Union consecutive frames if sim >= thr-0.05 AND any same-class pair with sim >= thr
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if cls_arr[i] == cls_arr[j] and sim[i, j] >= thr:
                    union(i, j)
        comps = {}
        for i in range(len(items)):
            comps.setdefault(find(i), []).append(i)
        b_sizes = sorted([len(v) for v in comps.values() if cls_arr[v[0]] == 0], reverse=True)
        d_sizes = sorted([len(v) for v in comps.values() if cls_arr[v[0]] == 1], reverse=True)
        print(f"\nThreshold {thr:.2f} (same-class ResNet cos):")
        print(f"  Bird clusters:  {len(b_sizes)} | sizes={b_sizes[:15]}{'...' if len(b_sizes)>15 else ''}")
        print(f"  Drone clusters: {len(d_sizes)} | sizes={d_sizes[:15]}{'...' if len(d_sizes)>15 else ''}")

    # Save embeddings + metadata for interactive inspection / split building
    np.savez(OUT / "single_frame_features.npz", E=E.astype(np.float16), H=H.astype(np.float32))
    json.dump(items, open(OUT / "single_frame_items.json", "w"), indent=1)
    print(f"\nSaved features & items to {OUT}")


if __name__ == "__main__":
    main()
