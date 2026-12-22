## Tiled inference on External_birdrone (Kaggle-trained models, no retraining)

| Model | Grid | Zoom | mAP50 | mAP50-95 | Bird AP50 | Drone AP50 | Bird R@0.25 | Drone R@0.25 | Bird R>=32 | FP@0.25 |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv8s (scratch) | 1x1 | 1.00x | 3.8 | 1.1 | 7.3 | 0.3 | 11.6 | 0.0 | 18.1 | 1659 |
| YOLOv8s (scratch) | 2x2 | 1.67x | 5.1 | 1.5 | 9.7 | 0.5 | 14.7 | 0.4 | 17.2 | 2444 |
| YOLOv8s (scratch) | 3x3 | 2.50x | 4.7 | 1.3 | 8.1 | 1.3 | 13.6 | 1.0 | 12.2 | 2921 |
| YOLOv8s (scratch) | 4x4 | 3.33x | 4.3 | 1.2 | 6.9 | 1.8 | 12.1 | 3.9 | 10.0 | 3659 |
| YOLOv8s (COCO) | 1x1 | 1.00x | 3.6 | 1.1 | 7.1 | 0.2 | 7.9 | 0.0 | 16.0 | 840 |
| YOLOv8s (COCO) | 2x2 | 1.67x | 4.7 | 1.4 | 8.8 | 0.5 | 12.8 | 0.5 | 19.8 | 2073 |
| YOLOv8s (COCO) | 3x3 | 2.50x | 5.1 | 1.5 | 8.7 | 1.5 | 13.9 | 1.5 | 15.7 | 2501 |
| YOLOv8s (COCO) | 4x4 | 3.33x | 4.6 | 1.3 | 7.3 | 2.0 | 11.6 | 3.7 | 11.0 | 3051 |
| YOLOv8s-P2 (COCO) | 1x1 | 1.00x | 5.2 | 1.6 | 10.0 | 0.5 | 12.5 | 0.0 | 21.4 | 1152 |
| YOLOv8s-P2 (COCO) | 2x2 | 1.67x | 5.7 | 1.7 | 10.7 | 0.8 | 16.3 | 0.2 | 20.8 | 1850 |
| YOLOv8s-P2 (COCO) | 3x3 | 2.50x | 5.5 | 1.6 | 9.0 | 1.9 | 15.0 | 0.8 | 13.6 | 2548 |
| YOLOv8s-P2 (COCO) | 4x4 | 3.33x | 4.2 | 1.2 | 5.9 | 2.5 | 13.1 | 1.6 | 11.6 | 3239 |

## Diagnostic: GT-centered crop recall (patch = max(64, 3*max_side), resized to 640x640)

| Model | Class | Sampled | R (IoU>=0.5, conf>=0.25) | R (IoU>=0.5, conf>=0.05) | R (IoU>=0.1, conf>=0.05) | Wrong class (IoU>=0.5, c>=0.05) |
|---|---|---|---|---|---|---|
| YOLOv8s (scratch) | Bird | 500 | 5.0 | 9.8 | 29.2 | 0.4 |
| YOLOv8s (scratch) | Drone | 500 | 1.2 | 1.8 | 2.6 | 1.4 |
| YOLOv8s (COCO) | Bird | 500 | 6.2 | 14.6 | 33.8 | 1.8 |
| YOLOv8s (COCO) | Drone | 500 | 1.2 | 4.0 | 7.0 | 0.0 |
| YOLOv8s-P2 (COCO) | Bird | 500 | 5.6 | 10.8 | 27.6 | 1.0 |
| YOLOv8s-P2 (COCO) | Drone | 500 | 1.2 | 2.4 | 4.2 | 0.2 |
