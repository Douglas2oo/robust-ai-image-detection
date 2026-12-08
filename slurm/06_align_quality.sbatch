#!/bin/bash
#SBATCH --job-name=aigi_alignq
#SBATCH --account=mscaispod2026
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# 格式对齐第 1 步：统计训练集真实图的 JPEG 质量与子采样（只读文件头），同时审计生成图格式。
# 输出写到个人目录 $RESULTS/format_alignment，不碰公共数据目录。
set -euo pipefail
source slurm/config.sh
activate_env
python -m scripts.estimate_jpeg_quality --data_root "$DATA" --manifest "$SPLITS/train.csv" \
  --out "$RESULTS/format_alignment/real_jpeg_quality.json" --workers "$SLURM_CPUS_PER_TASK"
