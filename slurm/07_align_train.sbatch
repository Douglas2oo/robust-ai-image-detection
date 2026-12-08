#!/bin/bash
#SBATCH --job-name=aigi_align
#SBATCH --account=mscaispod2026
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# 格式对齐第 2 步：只重抽训练集特征（验证集和测试集缓存不变，直接复用），
# 训练 clip_align 与 clip_align_dsp-jpeg，再与已有模型统一评测，并对照预先写下的 4 条预测。
# 已完成的步骤会自动跳过，超时后直接重新提交即可。结果写到 $RESULTS/align，不覆盖已有结果。
set -euo pipefail
source slurm/config.sh
activate_env
export HF_HUB_OFFLINE=1
C=clip_detector/configs/aligned.yaml
Q="$RESULTS/format_alignment/real_jpeg_quality.json"
[ -f "$Q" ] || { echo "[error] $Q not found; run slurm/06_align_quality.sbatch first"; exit 1; }
[ -f "$FEATS/val_eval.pt" ] || { echo "[error] $FEATS/val_eval.pt missing"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv

python -m clip_detector.cache_features --config $C --only train $PATH_ARGS     # -> $FEATS/train_align.pt
python -m clip_detector.train          --config $C $PATH_ARGS                  # -> $RUNS/clip_align
python -m clip_detector.train_dsp      --config $C --families jpeg $PATH_ARGS  # -> $RUNS/clip_align_dsp-jpeg

OUT="$RESULTS/align"
python -m scripts.evaluate --feat_dir "$FEATS/test" --out_dir "$OUT" --save_preds --runs \
  "$RUNS/clip_noaug" "$RUNS/clip_aug" "$RUNS/clip_noaug_dsp-jpeg" "$RUNS/clip_align" "$RUNS/clip_align_dsp-jpeg"
python -m scripts.compare_runs --summary "$OUT/summary.csv" --out "$OUT/compare_bal_acc.md"
python -m scripts.compare_runs --summary "$OUT/summary.csv" --metric auroc --out "$OUT/compare_auroc.md"
python -m scripts.check_alignment --summary "$OUT/summary.csv" --runs_dir "$RUNS" \
  --val_cache "$FEATS/val_eval.pt" --out "$OUT/predictions.md"
