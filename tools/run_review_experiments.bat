@echo off
REM ===========================================================================
REM  Rev. 6 - checks asked for by the pre-submission review.
REM  Run from:  D:\PROGRAMMING\dr shimaa\code\lcms_db
REM
REM  Part 1 (about 1 hour, no training):
REM    - software versions  -> runs\environment.txt
REM    - positive cells per object for each assignment rule -> runs\ASSIGNMENT_STATS.md
REM    - every ablation checkpoint scored on the clean VALIDATION split (eval_v2_val)
REM  Part 2 (about 19 hours): B0 and C3 repeated with seeds 1 and 2, scored on
REM    test and validation.
REM  Then: runs\REVIEW_TABLES.md
REM  Finished steps are skipped, so the file can be re-started after an interruption.
REM  Set RUN_PART2=0 to run part 1 only.
REM ===========================================================================
setlocal
set CLEAN=D:/PROGRAMMING/dr shimaa/Bird vs Drone kaggel/Dataset_clean
set TIMG=%CLEAN%/test/images
set TLBL=%CLEAN%/test/labels
set VIMG=%CLEAN%/val/images
set VLBL=%CLEAN%/val/labels
set RUN_PART2=1

echo [1/4] software versions
(
  python --version
  python -c "import torch, torchvision; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version()); print('torchvision', torchvision.__version__); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
  python -c "import ultralytics, cv2, numpy; print('ultralytics', ultralytics.__version__); print('opencv', cv2.__version__); print('numpy', numpy.__version__)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  pip freeze
) > runs\environment.txt 2>&1

echo [2/4] assignment statistics
if not exist runs\ASSIGNMENT_STATS.md python tools\assignment_stats.py --labels "%CLEAN%/train/labels" || goto :err

echo [3/4] ablation checkpoints on the clean validation split
for %%C in (A0_plain A1_p2 A2_p2_msfe A3_p2_msfe_cbam A4_p2_msfe_cbam_bff A5_full_ciou A6_full_wiou B0_plain_sa B1_p2_sa B2_p2_msfe_sa B3_p2_msfe_cbam_sa B4_p2_msfe_cbam_bff_sa B5_full_ciou_sa A7_full_wiou_scaleaware A7_full_wiou_scaleaware_s1 A7_full_wiou_scaleaware_s2 C1_sa_obj1 C2_sa_single_cell C3_sa_all_levels) do call :val %%C || goto :err

if "%RUN_PART2%"=="1" (
  echo [4/4] repeated runs of B0 and C3
  for %%C in (B0_plain_sa_s1 B0_plain_sa_s2 C3_sa_all_levels_s1 C3_sa_all_levels_s2) do call :train %%C || goto :err
)
python tools\collect_review.py
echo.
echo Done. Results are in runs\REVIEW_TABLES.md, runs\ASSIGNMENT_STATS.md and runs\environment.txt
goto :eof

:val
if exist runs\%1\eval_v2_val\eval_v2.json (
  echo [skip] %1 already scored on validation
  exit /b 0
)
if not exist runs\%1\best.pt (
  echo [missing] runs\%1\best.pt - skipped
  exit /b 0
)
python tools\evaluate_v2.py --config configs\%1.yaml --checkpoint runs\%1\best.pt --images "%VIMG%" --labels "%VLBL%" --out runs\%1\eval_v2_val --timing-images 5 --device cuda || exit /b 1
exit /b 0

:train
if not exist runs\%1\best.pt (
  echo [train] %1
  python train.py --config configs\%1.yaml --device cuda:0 || exit /b 1
)
if not exist runs\%1\eval_v2_test\eval_v2.json python tools\evaluate_v2.py --config configs\%1.yaml --checkpoint runs\%1\best.pt --images "%TIMG%" --labels "%TLBL%" --out runs\%1\eval_v2_test --device cuda || exit /b 1
call :val %1 || exit /b 1
exit /b 0

:err
echo FAILED at the step above. Fix and re-run this file; finished steps are skipped.
exit /b 1
