"""格式对齐实验：对照运行前写下的 4 条预测，并输出主要指标对比表。

  python -m scripts.check_alignment --summary $RESULTS/align/summary.csv --runs_dir $RUNS \
      --val_cache $FEATS/val_eval.pt --out $RESULTS/align/predictions.md

预测与判定标准在 docs/format_alignment.md 中预先写定，这里只做机械判定，不调整阈值：
  P1 格式对齐后，分类头权重落在前 2 个 JPEG 退化方向上的比例低于 1.0%
     参照：无增强 5.1%，有增强 1.7%，随机方向期望 0.26%
  P2 不做增强、不做 DSP，SD1.4 在 JPEG 50 下的平衡准确率不低于 90.0%；无增强为 69.1%
  P3 在格式对齐基础上再加 DSP-JPEG 几乎没有增益：验证集在至少 2 个种子上选出 k=0，
     或者未见生成器 8 种条件平均的差距小于 1.0 个百分点
  P4 未见生成器原图平均不低于 74.7%，即比无增强的 75.7% 低不超过 1 个百分点
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from clip_detector.model import load_head
from clip_detector.train_dsp import load_val_views, nuisance_basis

PERT = ["clean", "jpeg90", "jpeg70", "jpeg50", "down0.5", "down0.25", "blur0.5", "blur1.0"]
CONFIGS = ["clip_noaug", "clip_aug", "clip_noaug_dsp-jpeg", "clip_align", "clip_align_dsp-jpeg"]


def weight_energy(run_dir: Path, basis: torch.Tensor, k: int):
    vals = []
    for hp in sorted(glob.glob(str(run_dir / "seed*" / "head.pt"))):
        head, _ = load_head(hp)
        w = head.fc.weight.detach().flatten()
        vals.append(float(((w @ basis[:, :k]) ** 2).sum() / (w ** 2).sum()))
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--val_cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = Path(a.runs_dir)
    S = pd.read_csv(a.summary)

    def v(cfg, test, pert="clean", m="bal_acc_mean"):
        r = S[(S.config == cfg) & (S.test == test) & (S.perturb == pert)]
        return 100 * float(r[m].iloc[0]) if len(r) else float("nan")

    def mean8(cfg, test):
        return float(np.mean([v(cfg, test, p) for p in PERT]))

    def worst8(cfg, test):
        return float(np.min([v(cfg, test, p) for p in PERT]))

    # ---- P1：权重能量，基于验证集估计的退化方向，与 DSP 分析使用同一方法
    xv, _yv, perturbs = load_val_views(a.val_cache)
    dim = xv.shape[-1]
    basis_jpeg, _, _ = nuisance_basis(xv, perturbs, ("jpeg",))
    basis_all, _, _ = nuisance_basis(xv, perturbs, ("jpeg", "down", "blur"))
    energy = {}
    for cfg in ("clip_noaug", "clip_aug", "clip_align"):
        energy[cfg] = {f"{name} k={k}": 100 * weight_energy(runs / cfg, b, k)
                       for name, b in (("JPEG", basis_jpeg), ("all", basis_all)) for k in (2, 8)}
    energy["random"] = {f"{name} k={k}": 100 * k / dim for name in ("JPEG", "all") for k in (2, 8)}

    # ---- P3：验证集选出的 k
    ks = []
    for lg in sorted(glob.glob(str(runs / "clip_align_dsp-jpeg" / "seed*" / "train_log.json"))):
        with open(lg) as fh:
            ks.append(int(json.load(fh)["chosen"]["k"]))

    p1 = energy["clip_align"]["JPEG k=2"]
    p2 = v("clip_align", "sd14", "jpeg50")
    d3 = mean8("clip_align_dsp-jpeg", "unseen_macro") - mean8("clip_align", "unseen_macro")
    p4 = v("clip_align", "unseen_macro")
    checks = [
        ("P1 JPEG 方向权重占比 < 1.0%", f"{p1:.2f}%", p1 < 1.0),
        ("P2 SD1.4 JPEG 50 >= 90.0", f"{p2:.1f}", p2 >= 90.0),
        ("P3 k=0 至少 2 个种子，或 8 种条件平均差 < 1.0", f"k={ks}, 差 {d3:+.1f}",
         (sum(k == 0 for k in ks) >= 2) or abs(d3) < 1.0),
        ("P4 未见生成器原图平均 >= 74.7", f"{p4:.1f}", p4 >= 74.7),
    ]

    lines = ["# 格式对齐：预测对照", "", "| 预测 | 结果 | 是否成立 |", "|---|---|---|"]
    lines += [f"| {n} | {r} | {'成立' if ok else '不成立'} |" for n, r, ok in checks]
    lines += ["", "## 分类头权重落在退化方向上的比例 %", "",
              "| 模型 | " + " | ".join(energy["random"]) + " |", "|---" * (len(energy["random"]) + 1) + "|"]
    lines += [f"| {cfg} | " + " | ".join(f"{x:.2f}" for x in e.values()) + " |" for cfg, e in energy.items()]

    rows = [("SD1.4 原图", lambda c: v(c, "sd14")),
            ("未见生成器平均 原图", lambda c: v(c, "unseen_macro")),
            ("Midjourney、ADM、BigGAN 平均", lambda c: np.mean([v(c, t) for t in ("midjourney", "adm", "biggan")])),
            ("ADM AUROC", lambda c: v(c, "adm", m="auroc_mean")),
            ("SD1.4 JPEG 50", lambda c: v(c, "sd14", "jpeg50")),
            ("未见生成器 8 种条件平均", lambda c: mean8(c, "unseen_macro")),
            ("LDM-200 原图", lambda c: v(c, "ext_ldm200")),
            ("LDM-200 8 种条件平均", lambda c: mean8(c, "ext_ldm200")),
            ("LDM-200 最差条件", lambda c: worst8(c, "ext_ldm200")),
            ("ProGAN 原图", lambda c: v(c, "ext_progan")),
            ("ProGAN 8 种条件平均", lambda c: mean8(c, "ext_progan")),
            ("ProGAN 最差条件", lambda c: worst8(c, "ext_progan"))]
    cfgs = [c for c in CONFIGS if c in set(S.config)]
    lines += ["", "## 主要指标 平衡准确率 %，3 个种子平均", "",
              "| 指标 | " + " | ".join(cfgs) + " |", "|---" * (len(cfgs) + 1) + "|"]
    for name, fn in rows:
        lines.append(f"| {name} | " + " | ".join(f"{fn(c):.1f}" for c in cfgs) + " |")

    text = "\n".join(lines) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
