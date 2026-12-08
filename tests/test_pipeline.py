"""端到端冒烟测试：清单 -> 特征缓存 -> 训练 -> 评测（缓存模式与逐图预测模式）。

使用随机初始化的小型 CLIP（tiny-random），不需要下载权重，CPU 上几十秒跑完：
  python -m unittest discover -s tests
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _run(*args):
    result = subprocess.run([sys.executable, "-m", *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise AssertionError(f"{' '.join(map(str, args))}\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}")
    return result.stdout


def _make_split(root: Path, name: str, n: int, rng, source="sd14"):
    rows = []
    for i in range(n):
        for label, kind, ext in ((0, "real", "jpg"), (1, source, "png")):
            rel = f"{name}/{kind}/{i}.{ext}"
            path = root / "data" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if label == 0:
                arr = rng.integers(0, 255, (40, 48, 3), dtype=np.uint8)
            else:
                arr = np.full((40, 40, 3), rng.integers(80, 200), np.uint8) + rng.integers(0, 10, (40, 40, 3), dtype=np.uint8)
            Image.fromarray(arr).save(path)
            rows.append(dict(relpath=rel, label=label, source=kind))
    (root / "manifests").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(root / "manifests" / f"{name}.csv", index=False)


class PipelineTest(unittest.TestCase):
    def test_dsp_projection_folds_into_head(self):
        import torch

        from clip_detector.model import LinearHead
        from clip_detector.train_dsp import fold_projection, nuisance_basis, project

        torch.manual_seed(0)
        feats = torch.randn(30, 3, 12)                       # [N, 视图, D]：clean + 两种退化
        basis, energy, used = nuisance_basis(feats, ["clean", "jpeg50", "blur1.0"], ("jpeg", "blur"))
        self.assertEqual(used, ["jpeg50", "blur1.0"])
        self.assertTrue(torch.all(energy[:-1] >= energy[1:]))
        head, b = LinearHead(12), basis[:, :4]
        folded = fold_projection(head, b)
        x = feats[:, 0]
        self.assertLess(float((head(project(x, b)) - folded(x)).abs().max()), 1e-5)
        self.assertLess(float((folded.fc.weight @ b).abs().max()), 1e-5)   # 权重与子空间正交
        # 沿子空间方向平移特征，折叠后的线性头输出不变
        self.assertLess(float((folded(x + 3.0 * b[:, 0]) - folded(x)).abs().max()), 1e-4)

    def test_format_alignment_only_touches_generated_images(self):
        import torch

        from common.data import ManifestImageDataset

        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(1)
            rows = []
            for label, ext in ((0, "jpg"), (1, "png")):
                Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(Path(tmp) / f"{label}.{ext}")
                rows.append(dict(relpath=f"{label}.{ext}", label=label))
            to_t = lambda im: torch.from_numpy(np.asarray(im).copy())
            kw = dict(views=2, seed=0, hflip=0.0)
            plain = ManifestImageDataset(pd.DataFrame(rows), tmp, "train_clean", to_t, **kw)
            align = ManifestImageDataset(pd.DataFrame(rows), tmp, "train_align", to_t, align_pairs=[(60, 2)], **kw)
            self.assertTrue(torch.equal(plain[0][0], align[0][0]))       # 真实图不变
            self.assertFalse(torch.equal(plain[1][0], align[1][0]))      # 生成图被压缩
            with self.assertRaises(ValueError):
                ManifestImageDataset(pd.DataFrame(rows), tmp, "train_align", to_t)

    def test_corruptions_and_metrics(self):
        from common.corruptions import EVAL_PERTURBS, apply_eval_perturb
        from common.metrics import binary_metrics

        img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (30, 50, 3), dtype=np.uint8))
        for name in EVAL_PERTURBS:
            self.assertEqual(apply_eval_perturb(img, name).size, img.size)
        m = binary_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9], 0.5)
        self.assertEqual(m["acc"], 1.0)
        self.assertEqual(m["auroc"], 1.0)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rng = np.random.default_rng(0)
            _make_split(tmp, "train", 24, rng)
            _make_split(tmp, "val", 8, rng)
            _make_split(tmp, "test_sd14", 8, rng)
            _make_split(tmp, "test_adm", 8, rng, source="adm")
            paths = ["--data_root", tmp / "data", "--manifest_dir", tmp / "manifests",
                     "--cache_dir", tmp / "cache", "--checkpoint_dir", tmp / "ckpt"]
            for name in ("baseline", "augmented"):
                text = (ROOT / "clip_detector" / "configs" / f"{name}.yaml").read_text(encoding="utf-8")
                for old, new in (("seeds: [0, 1, 2]", "seeds: [0, 1]"), ("epochs: 400", "epochs: 5"),
                                 ("learning_rates: [0.001, 0.0003, 0.0001]", "learning_rates: [0.01]"),
                                 ("weight_decays: [0.0, 0.0001, 0.01]", "weight_decays: [0.0]"),
                                 ("num_workers: auto", "num_workers: 0"), ("batch_size: 64", "batch_size: 16")):
                    self.assertIn(old, text)
                    text = text.replace(old, new)
                cfg = tmp / f"{name}.yaml"
                cfg.write_text(text, encoding="utf-8")
                _run("clip_detector.cache_features", "--config", cfg, "--model", "tiny-random", *paths)
                _run("clip_detector.train", "--config", cfg, *paths)
            # 格式对齐：先统计真实图的 JPEG 质量，再抽训练特征并训练
            q = tmp / "align" / "q.json"
            _run("scripts.estimate_jpeg_quality", "--data_root", tmp / "data", "--manifest",
                 tmp / "manifests" / "train.csv", "--out", q, "--workers", 1)
            info = json.loads(q.read_text())
            self.assertEqual(len(info["pairs"]), 24)
            self.assertEqual({tuple(p) for p in info["pairs"]}, {(75, 2)})   # Pillow 默认 quality=75, 4:2:0
            text = (ROOT / "clip_detector" / "configs" / "aligned.yaml").read_text(encoding="utf-8")
            for old, new in (("seeds: [0, 1, 2]", "seeds: [0]"), ("epochs: 400", "epochs: 5"),
                             ("learning_rates: [0.001, 0.0003, 0.0001]", "learning_rates: [0.01]"),
                             ("weight_decays: [0.0, 0.0001, 0.01]", "weight_decays: [0.0]"),
                             ("num_workers: auto", "num_workers: 0"), ("batch_size: 64", "batch_size: 16")):
                self.assertIn(old, text)
                text = text.replace(old, new)
            (tmp / "aligned.yaml").write_text(text, encoding="utf-8")
            _run("clip_detector.cache_features", "--config", tmp / "aligned.yaml", "--only", "train",
                 "--model", "tiny-random", "--quality_file", q, *paths)
            _run("clip_detector.train", "--config", tmp / "aligned.yaml", *paths)
            self.assertTrue((tmp / "ckpt" / "clip_align" / "seed0" / "head.pt").is_file())

            self.assertTrue((tmp / "cache" / "train_clean.pt").is_file())
            self.assertTrue((tmp / "cache" / "train_aug.pt").is_file())
            self.assertTrue((tmp / "ckpt" / "clip_aug" / "seed1" / "head.pt").is_file())

            _run("scripts.evaluate", "--runs", tmp / "ckpt" / "clip_noaug", tmp / "ckpt" / "clip_aug",
                 "--feat_dir", tmp / "cache" / "test", "--out_dir", tmp / "eval", "--save_preds",
                 "--unseen", "adm")
            summary = pd.read_csv(tmp / "eval" / "summary.csv")
            self.assertEqual(set(summary.config), {"clip_noaug", "clip_aug"})
            self.assertEqual(set(summary.test), {"sd14", "adm", "unseen_macro"})
            self.assertEqual(summary.perturb.nunique(), 8)

            # 逐图预测模式（ResNet 等模型使用的入口）必须得到相同的汇总
            preds = sorted((tmp / "eval").glob("preds_*.csv.gz"))
            _run("scripts.evaluate", "--preds", *preds, "--out_dir", tmp / "eval2", "--unseen", "adm")
            again = pd.read_csv(tmp / "eval2" / "summary.csv")
            key = ["config", "test", "perturb"]
            a = summary.sort_values(key).reset_index(drop=True)
            b = again.sort_values(key).reset_index(drop=True)
            num = a.select_dtypes("number").columns
            np.testing.assert_allclose(a[num].values, b[num].values, atol=1e-6, equal_nan=True)

            # DSP：折叠后的检查点可被统一评测直接读取；k=0 时与普通线性头的做法等价
            _run("clip_detector.train_dsp", "--config", tmp / "baseline.yaml", "--ks", "0", "2", *paths)
            self.assertTrue((tmp / "ckpt" / "clip_noaug_dsp" / "dsp_analysis.json").is_file())
            _run("scripts.evaluate", "--runs", tmp / "ckpt" / "clip_noaug_dsp", "--feat_dir",
                 tmp / "cache" / "test", "--out_dir", tmp / "eval_dsp", "--unseen", "adm")
            _run("scripts.compare_runs", "--summary", tmp / "eval_dsp" / "summary.csv")

            out = _run("scripts.predict", "--checkpoint", tmp / "ckpt" / "clip_aug" / "seed0" / "head.pt",
                       "--model", "tiny-random", tmp / "data" / "test_adm" / "adm" / "0.png")
            self.assertIn("P(AI)=", out)


if __name__ == "__main__":
    unittest.main()
