"""统计训练集真实图的 JPEG 质量与色度子采样，供格式对齐使用。

  python -m scripts.estimate_jpeg_quality --data_root $DATA --manifest $SPLITS/train.csv \
      --out $RESULTS/format_alignment/real_jpeg_quality.json --workers 8

做法：只读 JPEG 文件头里的量化表，不解码像素。把亮度表与色度表和 IJG 标准表在质量 1 到 100
下的缩放结果逐一比较，取平均绝对误差最小的质量。Pillow 不同版本返回的量化表顺序可能是自然顺序或
之字形顺序，两种都比较。非标准量化表也会落到最接近的质量，并在 dist 中记录误差。

输出 JSON：
  pairs     [[quality, subsampling], ...]，每张 JPEG 真实图一项；训练时从中均匀抽样
  summary   格式统计、质量分位数、子采样分布、非标准表比例
  同目录下另存逐图明细 CSV，并同时统计生成图的格式，作为数据审计。
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common.data import read_manifest

STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.int64)
STD_CHROMA = np.array([
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32, dtype=np.int64)
ZIGZAG = np.array([
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52,
    45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63])


def _scaled(base: np.ndarray, q: int) -> np.ndarray:
    scale = 5000 // q if q < 50 else 200 - 2 * q
    return np.clip((base * scale + 50) // 100, 1, 255)


# [100, 2 种顺序, 64]
_REF_LUMA = np.stack([np.stack([_scaled(STD_LUMA, q), _scaled(STD_LUMA, q)[ZIGZAG]]) for q in range(1, 101)])
_REF_CHROMA = np.stack([np.stack([_scaled(STD_CHROMA, q), _scaled(STD_CHROMA, q)[ZIGZAG]]) for q in range(1, 101)])


def estimate_quality(tables) -> tuple[int, float]:
    """量化表 -> (最接近的 IJG 质量, 平均绝对误差)。"""
    luma = np.asarray(tables[0], dtype=np.int64)
    err = np.abs(_REF_LUMA - luma).mean(-1)                       # [100, 2]
    if 1 in tables:
        err = (err + np.abs(_REF_CHROMA - np.asarray(tables[1], dtype=np.int64)).mean(-1)) / 2
    q_idx, _order = np.unravel_index(np.argmin(err), err.shape)
    return int(q_idx + 1), float(err[q_idx, _order])


def inspect(path: str) -> dict:
    out = dict(format=None, quality=-1, dist=np.nan, subsampling=-1, width=-1, height=-1, error="")
    try:
        with Image.open(path) as im:
            out.update(format=im.format, width=im.width, height=im.height)
            if im.format == "JPEG":
                from PIL import JpegImagePlugin

                out["quality"], out["dist"] = estimate_quality(im.quantization)
                out["subsampling"] = int(JpegImagePlugin.get_sampling(im))
    except Exception as e:  # 损坏文件只记录，不中断
        out["error"] = str(e)[:200]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--manifest", required=True, help="通常是 $SPLITS/train.csv")
    ap.add_argument("--out", required=True, help="输出 JSON 路径")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--nonstandard_dist", type=float, default=2.0,
                    help="平均绝对误差超过该值的量化表记为非标准表，只用于统计")
    a = ap.parse_args()

    df = read_manifest(a.manifest)
    paths = [os.path.join(a.data_root, p) for p in df["relpath"]]
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        info = list(ex.map(inspect, paths, chunksize=64))
    det = pd.concat([df[["relpath", "label", "source"]].reset_index(drop=True), pd.DataFrame(info)], axis=1)

    real = det[det.label == 0]
    rj = real[real.format == "JPEG"]
    pairs = rj[["quality", "subsampling"]].astype(int).values.tolist()
    q = rj["quality"].to_numpy()
    summary = dict(
        manifest=str(Path(a.manifest).resolve()),
        n_real=int(len(real)), n_real_jpeg=int(len(rj)),
        real_formats=real["format"].fillna("unreadable").value_counts().to_dict(),
        fake_formats=det[det.label == 1]["format"].fillna("unreadable").value_counts().to_dict(),
        fake_sizes_top=det[det.label == 1].assign(size=lambda d: d.width.astype(str) + "x" + d.height.astype(str))
                           ["size"].value_counts().head(5).to_dict(),
        quality_quantiles={str(p): float(np.percentile(q, p)) for p in (1, 5, 25, 50, 75, 95, 99)} if len(q) else {},
        quality_top=rj["quality"].value_counts().head(10).to_dict(),
        subsampling=rj["subsampling"].map({0: "4:4:4", 1: "4:2:2", 2: "4:2:0", -1: "unknown"})
                      .value_counts().to_dict(),
        nonstandard_fraction=float((rj["dist"] > a.nonstandard_dist).mean()) if len(rj) else None,
        unreadable=int((det["error"] != "").sum()),
    )
    if not pairs:
        raise SystemExit("[error] no JPEG real images found; format alignment is not applicable")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    det.to_csv(out.with_suffix(".details.csv"), index=False)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(dict(pairs=pairs, summary=summary), fh, indent=1)
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"[done] {out}: {len(pairs)} (quality, subsampling) pairs")


if __name__ == "__main__":
    main()
