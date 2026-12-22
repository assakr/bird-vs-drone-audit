"""
check_mendeley_origin.py - Compare the original Mendeley Data release (DOI: 10.17632/6ghdz52pd7)
against the local Kaggle copy to determine whether the misaligned validation bird labels
were already present in Mendeley Data, and download Raw DataSet links .xlsx.
"""
import hashlib, json, os, urllib.request
from pathlib import Path
from collections import Counter

OUT = Path("runs/mendeley_origin")
OUT.mkdir(parents=True, exist_ok=True)
KAGGLE = Path("D:/PROGRAMMING/dr shimaa/Bird vs Drone kaggel/Dataset")
API = "https://data.mendeley.com/public-api/datasets/6ghdz52pd7"


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("Fetching Mendeley Data metadata (latest version)...", flush=True)
    meta = fetch_json(API)
    ver = meta.get("version")
    files = meta.get("files", [])
    print(f"Dataset: {meta.get('name')} | version={ver} | publish_date={meta.get('publish_date')} | n_files={len(files)}")
    print("Versions listed:", [v.get("version") for v in meta.get("versions", [])])

    # Save version info + non-per-image files
    special = [f for f in files if f["filename"].endswith((".xlsx", ".csv", ".zip", ".md", ".txt"))
               and not any(f["filename"].startswith(p) for p in ("BT ", "DT ", "BV ", "DV ", "BTR ", "DTR "))]
    print("\nSpecial files on Mendeley:")
    for f in special:
        print(f"  {f['filename']} ({f['size']} bytes) | url={f['content_details']['download_url']}")
        if f["filename"].endswith(".xlsx"):
            dst = OUT / "Raw_DataSet_links.xlsx"
            if not dst.exists():
                try:
                    req = urllib.request.Request(f["content_details"]["download_url"], headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        dst.write_bytes(resp.read())
                    print(f"    -> downloaded to {dst} ({dst.stat().st_size} bytes)")
                except Exception as e:
                    print(f"    -> download skipped ({e})")

    # Index Mendeley files by filename
    m_by_name = {f["filename"]: f for f in files}
    # Check what hash field Mendeley exposes
    sample_cd = files[1]["content_details"] if len(files) > 1 else {}
    print("\nSample content_details keys:", list(sample_cd.keys()), "sha256_hash?", "sha256_hash" in sample_cd)

    report = {
        "mendeley_version": ver,
        "mendeley_publish_date": meta.get("publish_date"),
        "mendeley_doi": meta.get("doi"),
        "mendeley_n_files": len(files),
        "versions": meta.get("versions", []),
        "comparisons": {},
    }

    # Compare every split/subdir against local Kaggle copy
    for split, sub in [("valid", "labels"), ("valid", "images"),
                       ("test", "labels"), ("test", "images"),
                       ("train", "labels"), ("train", "images")]:
        d = KAGGLE / split / sub
        local_files = sorted(os.listdir(d))
        stats = Counter()
        diff_examples = []
        hash_checked = 0
        for name in local_files:
            # Skip non-image/label
            if not name.lower().endswith((".jpg", ".jpeg", ".png", ".txt")):
                continue
            mf = m_by_name.get(name)
            if mf is None:
                stats["missing_on_mendeley"] += 1
                if len(diff_examples) < 5:
                    diff_examples.append({"file": name, "reason": "missing_on_mendeley"})
                continue
            lp = d / name
            lsz = lp.stat().st_size
            msz = mf["size"]
            m_sha = mf.get("content_details", {}).get("sha256_hash")
            if lsz != msz:
                stats["size_mismatch"] += 1
                if len(diff_examples) < 5:
                    diff_examples.append({"file": name, "reason": f"size {lsz} vs {msz}"})
            elif m_sha:
                l_sha = sha256_file(lp)
                hash_checked += 1
                if l_sha.lower() == m_sha.lower():
                    stats["exact_sha256_match"] += 1
                else:
                    stats["sha256_mismatch"] += 1
                    if len(diff_examples) < 5:
                        diff_examples.append({"file": name, "reason": "sha256_mismatch"})
            else:
                stats["size_match_no_hash"] += 1
        # Split BV vs DV for valid
        if split == "valid":
            for pref in ("BV ", "DV "):
                p_stats = Counter()
                p_local = [n for n in local_files if n.startswith(pref)]
                for name in p_local:
                    mf = m_by_name.get(name)
                    if mf is None:
                        p_stats["missing_on_mendeley"] += 1
                        continue
                    lp = d / name
                    m_sha = mf.get("content_details", {}).get("sha256_hash")
                    if lp.stat().st_size != mf["size"]:
                        p_stats["size_mismatch"] += 1
                    elif m_sha and sha256_file(lp).lower() == m_sha.lower():
                        p_stats["exact_sha256_match"] += 1
                    elif m_sha:
                        p_stats["sha256_mismatch"] += 1
                    else:
                        p_stats["size_match_no_hash"] += 1
                key = f"{split}/{sub}/{pref.strip()}"
                report["comparisons"][key] = {"local_count": len(p_local), "stats": dict(p_stats)}
                print(f"  {key:20s}: local={len(p_local):5d} | {dict(p_stats)}")
        key = f"{split}/{sub}"
        report["comparisons"][key] = {"local_count": len(local_files), "hash_checked": hash_checked,
                                      "stats": dict(stats), "diff_examples": diff_examples}
        print(f"  {key:20s}: local={len(local_files):5d} | {dict(stats)}")
        if diff_examples:
            print(f"    diffs: {diff_examples}")

    # Direct content download check on 10 confirmed-misaligned BV labels from label_audit
    rev_path = Path("runs/label_audit/review/review_index.json")
    dl_checks = []
    if rev_path.exists():
        ridx = json.load(open(rev_path))
        bv_sample = [r["image"] for r in ridx if r["split"] == "valid" and r["status"] == "suspect" and r["image"].startswith("BV ")][:10]
        print(f"\nDirect byte-for-byte download check on {len(bv_sample)} confirmed-misaligned BV labels:")
        for img_name in bv_sample:
            tname = Path(img_name).stem + ".txt"
            mf = m_by_name.get(tname)
            if not mf:
                dl_checks.append({"file": tname, "status": "missing"})
                continue
            url = mf["content_details"]["download_url"]
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    m_bytes = resp.read()
                l_bytes = (KAGGLE / "valid" / "labels" / tname).read_bytes()
                same = (m_bytes == l_bytes)
                dl_checks.append({"file": tname, "identical": same, "m_len": len(m_bytes), "l_len": len(l_bytes)})
                print(f"  {tname}: identical={same} ({len(m_bytes)} vs {len(l_bytes)} bytes)")
            except Exception as e:
                dl_checks.append({"file": tname, "error": str(e)})
                print(f"  {tname}: download unavailable ({e})")
                break
    report["direct_download_checks"] = dl_checks

    # Also check how many BV files exist in total on Mendeley vs Kaggle
    m_prefixes = Counter(f["filename"].split(" (")[0] for f in files if " (" in f["filename"])
    print("\nMendeley filename prefix counts (jpg+txt):", dict(m_prefixes))
    report["mendeley_prefix_counts"] = dict(m_prefixes)

    json.dump(report, open(OUT / "mendeley_comparison.json", "w"), indent=2)
    print(f"\nSaved {OUT / 'mendeley_comparison.json'}")


if __name__ == "__main__":
    main()
