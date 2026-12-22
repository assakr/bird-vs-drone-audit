"""
build_video_split.py - Segment BT/DT/DV into contiguous video shots, merge same-video
shots across DT and DV using ResNet cosine similarity, and render visual contact sheets
for verification before building the 3-fold video-disjoint cross-validation split.
"""
import json
from pathlib import Path
import cv2, numpy as np

OUT = Path("runs/video_split")
items = json.load(open(OUT / "single_frame_items.json"))
z = np.load(OUT / "single_frame_features.npz")
E = z["E"].astype(np.float32)
sim = E @ E.T
np.fill_diagonal(sim, 0.0)


def segment_and_merge(prefix_list, cut_thr=0.80, merge_thr=0.82):
    # Step 1: contiguous shot segmentation in natural filename order
    shots = []
    for p in prefix_list:
        idxs = [i for i, x in enumerate(items) if x["prefix"] == p]
        cur = [idxs[0]]
        for k in range(1, len(idxs)):
            prev_i, cur_i = idxs[k - 1], idxs[k]
            if sim[prev_i, cur_i] < cut_thr:
                shots.append((p, cur))
                cur = [cur_i]
            else:
                cur.append(cur_i)
        shots.append((p, cur))

    # Step 2: union-find merge of shots with max pair cosine >= merge_thr (cross-shot or DT/DV)
    parent = list(range(len(shots)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    merges = []
    for i in range(len(shots)):
        ii = np.array(shots[i][1])
        for j in range(i + 1, len(shots)):
            jj = np.array(shots[j][1])
            smat = sim[np.ix_(ii, jj)]
            mx = float(smat.max())
            if mx >= merge_thr:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
                    merges.append((i, j, round(mx, 3), shots[i][0], shots[j][0]))

    comps = {}
    for si, (p, idxs) in enumerate(shots):
        comps.setdefault(find(si), []).append((p, idxs))

    clusters = []
    for k, parts in sorted(comps.items(), key=lambda kv: -sum(len(x[1]) for x in kv[1])):
        all_idxs = sorted(i for _, idxs in parts for i in idxs)
        sources = sorted({p for p, _ in parts})
        clusters.append({"n": len(all_idxs), "sources": sources, "n_shots": len(parts),
                         "indices": all_idxs,
                         "first": items[all_idxs[0]]["file"],
                         "last": items[all_idxs[-1]]["file"]})
    return shots, merges, clusters


def render_sheet(clusters, out_path, tag):
    tw, th = 160, 120
    cols = 4  # label cell + 3 sample frames (first, mid, last)
    rows = len(clusters)
    canvas = np.full((rows * th, cols * tw, 3), 255, dtype=np.uint8)
    for r, cl in enumerate(clusters):
        idxs = cl["indices"]
        picks = [idxs[0], idxs[len(idxs) // 2], idxs[-1]]
        y0 = r * th
        # Text label cell
        cv2.putText(canvas, f"{tag} C{r:02d}", (8, y0 + 30), 0, 0.7, (0, 0, 0), 2)
        cv2.putText(canvas, f"n={cl['n']} ({','.join(cl['sources'])})", (8, y0 + 58), 0, 0.45, (40, 40, 40), 1)
        cv2.putText(canvas, cl["first"][:16], (8, y0 + 82), 0, 0.38, (80, 80, 80), 1)
        cv2.putText(canvas, cl["last"][:16], (8, y0 + 102), 0, 0.38, (80, 80, 80), 1)
        for c, idx in enumerate(picks, start=1):
            im = cv2.imread(items[idx]["img_path"])
            im = cv2.resize(im, (tw - 4, th - 4))
            canvas[y0 + 2:y0 + th - 2, c * tw + 2:(c + 1) * tw - 2] = im
        cv2.line(canvas, (0, y0 + th - 1), (cols * tw, y0 + th - 1), (200, 200, 200), 1)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


b_shots, b_merges, b_cl = segment_and_merge(["BT"], cut_thr=0.80, merge_thr=0.82)
d_shots, d_merges, d_cl = segment_and_merge(["DT", "DV"], cut_thr=0.80, merge_thr=0.82)

print(f"Bird shots={len(b_shots)}, merges={len(b_merges)}, clusters={len(b_cl)}")
for i, c in enumerate(b_cl):
    print(f"  B{i:02d}: n={c['n']:3d}, shots={c['n_shots']}, {c['first']} .. {c['last']}")

print(f"\nDrone shots={len(d_shots)}, merges={len(d_merges)}, clusters={len(d_cl)}")
for i, c in enumerate(d_cl):
    print(f"  D{i:02d}: n={c['n']:4d}, shots={c['n_shots']}, src={c['sources']}, {c['first']} .. {c['last']}")

# Check max cross-cluster cosine similarity for sanity!
def cross_max(cls_list):
    top = []
    for i in range(len(cls_list)):
        ii = np.array(cls_list[i]["indices"])
        for j in range(i + 1, len(cls_list)):
            jj = np.array(cls_list[j]["indices"])
            mx = float(sim[np.ix_(ii, jj)].max())
            top.append((mx, i, j))
    top.sort(reverse=True)
    return top[:5]

print("\nTop 5 cross-cluster similarities (Bird):", cross_max(b_cl))
print("Top 5 cross-cluster similarities (Drone):", cross_max(d_cl))

render_sheet(b_cl, OUT / "bird_clusters.jpg", "B")
render_sheet(d_cl, OUT / "drone_clusters.jpg", "D")
json.dump({"bird": b_cl, "drone": d_cl}, open(OUT / "clusters_raw.json", "w"), indent=1)
print(f"\nSaved contact sheets to {OUT / 'bird_clusters.jpg'} and {OUT / 'drone_clusters.jpg'}")
