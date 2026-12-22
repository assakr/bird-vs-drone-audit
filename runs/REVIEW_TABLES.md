## 1. Ablation runs on the clean validation split and on the test split

| Run | Val mAP50 | Val mAP50-95 | Test mAP50 | Test mAP50-95 |
|---|---|---|---|---|
| A0_plain | 13.7 | 4.9 | 12.9 | 3.9 |
| A1_p2 | 17.3 | 6.4 | 16.0 | 5.6 |
| A2_p2_msfe | 28.7 | 11.1 | 23.1 | 7.5 |
| A3_p2_msfe_cbam | 39.7 | 15.1 | 24.2 | 7.7 |
| A4_p2_msfe_cbam_bff | 47.3 | 19.3 | 30.3 | 9.7 |
| A5_full_ciou | 50.2 | 21.6 | 30.9 | 11.5 |
| A6_full_wiou | 33.1 | 12.3 | 28.0 | 8.8 |
| B0_plain_sa | 85.0 | 47.4 | 82.7 | 37.3 |
| B1_p2_sa | 77.8 | 40.8 | 77.2 | 34.6 |
| B2_p2_msfe_sa | 83.1 | 43.1 | 63.9 | 29.5 |
| B3_p2_msfe_cbam_sa | 82.6 | 43.9 | 82.5 | 37.4 |
| B4_p2_msfe_cbam_bff_sa | 85.1 | 47.9 | 84.0 | 39.7 |
| B5_full_ciou_sa | 86.4 | 49.7 | 79.5 | 38.5 |
| A7_full_wiou_scaleaware | 81.1 | 43.1 | 75.6 | 33.5 |
| C1_sa_obj1 | 78.0 | 40.2 | 65.2 | 28.9 |
| C2_sa_single_cell | 0.3 | 0.1 | 0.0 | 0.0 |
| C3_sa_all_levels | 90.6 | 51.4 | 82.8 | 38.9 |

## 2. Repeated runs (mean ± sample std)

| Config | Runs | Test mAP50 | Test mAP50-95 | Val mAP50 | Val mAP50-95 |
|---|---|---|---|---|---|
| B0_plain_sa | 3 | 82.4 ± 4.0 | 37.5 ± 2.7 | 85.3 ± 0.5 | 47.6 ± 0.3 |
| C3_sa_all_levels | 3 | 80.7 ± 7.1 | 37.4 ± 4.5 | 87.7 ± 4.9 | 48.7 ± 5.4 |
| A7_full_wiou_scaleaware | 3 | 79.2 ± 3.4 | 35.3 ± 1.7 | 83.7 ± 2.3 | 45.5 ± 2.1 |

B0_plain_sa - A7, test mAP50: +3.1 points (Welch 95% interval -5.3 to +11.6)
B0_plain_sa - A7, val mAP50: +1.6 points (Welch 95% interval -3.7 to +6.9)
C3_sa_all_levels - A7, test mAP50: +1.5 points (Welch 95% interval -13.3 to +16.3)
C3_sa_all_levels - A7, val mAP50: +4.1 points (Welch 95% interval -6.1 to +14.3)
