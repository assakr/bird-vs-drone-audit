## YOLOv8s module ablation on the 3-fold video-disjoint split (1,924 images, 29 videos)

All 6 variants share identical backbone-only COCO initialization (layers 0-9, 162/162 tensors) and epochs=50. Variants `base`, `p2`, `cbam`, and `bff` ran with `batch=12, amp=True`; `transformer` ran with `batch=12, amp=False` and `all` with `batch=6, amp=False` (FP32 to avoid FP16 NaN in `TransformerBlock`, `batch=6` to fit 6 GB VRAM).

### Primary score: fixed final epoch (`last.pt`, zero test-fold selection leakage)

| Variant | Params (M) | Pooled mAP50 | Pooled mAP50-95 | Bird AP50 | Drone AP50 | Fold mean +/- std mAP50 |
|---|---|---|---|---|---|---|
| base | 11.14 | 40.7 | 19.6 | 14.3 | 67.2 | 42.8 +/- 10.9 |
| p2 | 10.64 | 48.5 | 22.2 | 20.6 | 76.3 | 49.9 +/- 6.9 |
| cbam | 11.48 | 43.7 | 18.8 | 16.7 | 70.7 | 44.8 +/- 7.7 |
| bff | 11.46 | 46.7 | 22.6 | 25.7 | 67.7 | 46.7 +/- 9.2 |
| transformer | 13.76 | 34.0 | 12.8 | 5.4 | 62.6 | 35.5 +/- 3.7 |
| all | 13.96 | 31.0 | 12.1 | 10.5 | 51.4 | 34.0 +/- 17.9 |

### Secondary score: `best.pt` (selected on held-out fold)

| Variant | Pooled mAP50 | Pooled mAP50-95 | Bird AP50 | Drone AP50 | Fold mean +/- std mAP50 |
|---|---|---|---|---|---|
| base | 46.5 | 23.6 | 17.3 | 75.7 | 48.8 +/- 13.1 |
| p2 | 49.0 | 22.5 | 27.2 | 70.7 | 49.1 +/- 7.7 |
| cbam | 47.6 | 20.3 | 24.3 | 71.0 | 51.2 +/- 6.8 |
| bff | 45.1 | 21.6 | 13.4 | 76.9 | 46.3 +/- 6.8 |
| transformer | 39.6 | 16.0 | 11.3 | 68.0 | 41.7 +/- 3.3 |
| all | 36.1 | 14.1 | 19.4 | 52.7 | 39.2 +/- 20.8 |
