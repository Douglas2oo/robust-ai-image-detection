# Internal notes for report finalization

This file supports revision of the English course-report draft. It is not included in `main.tex` or the PDF. Paths below are relative to the `Final_Project/` directory unless stated otherwise.

## Source mapping

| Report material | Primary evidence |
| --- | --- |
| Six-page CVPR body, references excluded; mandatory team roles and timeline | `MAIE5421_CourseProject_Guidelines.pdf`, p. 1; AI-image-detection requirements on p. 7 |
| Names, proposal scope and planned dates | `Proposal_v2.pdf`; original schedule in `六人分工与周计划.md` |
| Current team contributions | User's December 5, 2026 role correction and account-to-name mapping, checked against Git history, the CLIP/ViT-B/16/ResNet files and `补充数据/` |
| Final data counts, classes, split protocol | `robust-ai-image-detection/manifests/splits_v1/` and data-preparation code; final 28,400-image training subset supersedes the proposal's approximate 40,000-image target |
| ResNet settings and clean results | `robust-ai-image-detection/resnet/`, especially `results/shared28400_seed0/training/` and `test/` |
| CLIP settings, metrics and calibration | `robust-ai-image-detection/clip_detector/`, `common/`, `results/clip/summary.csv` and `docs/clip_results.md` |
| Frozen ViT settings and three-seed results | `robust-ai-image-detection/result/vit-B/16/`, especially `full/results/` |
| Paired-feature diagnostics, DSP ablations, external results | `补充数据/数据总结.md`, `AI_Image_Detection_Team11_v2.pptx` and accompanying presentation script; these supplement the repository metrics |
| Agreed interpretation and reproducibility boundaries | `report/experiment_readiness_summary.md` |

The supplied summaries support reporting DSP and external experiments as completed team experiments. Their absent code and raw exports are reproducibility gaps, not a reason to relabel the provided experiments as unperformed. Repository documentation can predate these supplements.

## Responsibility update (December 5, 2026)

The report's contribution table replaces the original planned assignments with the user's stated division: MA Ruize and SHEN Daliang share CLIP work; MA Ruize also handles the supplementary experiments and oral presentation, while SHEN Daliang writes the report. ZHAI Chengpeng and ZHAN Hanhui share ViT-B/16 work. ZHANG Sijie and ZHANG Yuyang share ResNet work and presentation slide preparation. The six individual rows retain those shared responsibilities while adding the concrete contributions supported by the confirmed account mapping below.

The user confirmed these Git author identities and real names:

| Git author name(s) | Team member | Supporting commits and scope |
| --- | --- | --- |
| `Ruize Ma` | MA Ruize | `f5e984d`: data manifests/audit; `52a8d9b`: shared evaluation and calibration/perturbation utilities; `32dd052`: SuperPOD environment, data preparation and batch jobs; `21de051`, `3795c5a`: CLIP implementation, results and figures |
| `Douglas2oo`, `Shen_dl` | SHEN Daliang | `8aed14e`: project scaffold; `e9a41f6`: frozen CLIP encoder pipeline; `fcc5d9f`, `d68bf38`: resumable caching and probe training; `b3e58d8`, `ca670c7`: recovery tests and workflow documentation; `02fd91b`: English report draft |
| `hanhuizhan643-dot` | ZHAN Hanhui | `50e90a9`, `5b1ccbd`: ViT-B/16 experiment code and three-seed training logs, predictions and metrics |
| `Zhang Sijie`, `zsj666345` | ZHANG Sijie | `14e630a`: ResNet implementation, training, validation/calibration and clean-test exports; `b1ddcdc`: merge of the ResNet PR |

The recovery workflow and tests refer to SHEN Daliang's documented development contributions in Git history; subsequent CLIP revisions changed the implementation, so this wording does not assert that the current pipeline retains every earlier recovery feature. ZHAI Chengpeng's and ZHANG Yuyang's shared roles, slide preparation, and MA Ruize's supplementary experiments/oral presentation follow the user's account of the work. A commit's author does not establish exclusive ownership, and the table does not infer unrecorded individual tasks or use commit counts as a workload measure.

The supplementary scope is limited to the documented degradation-direction diagnosis, DSP ablations, and LDM-200/ProGAN external tests. The available ViT results are `vit_b16_noaug`: the configuration enables horizontal flips but disables JPEG/downsampling/blur training augmentation. The table therefore describes horizontal-flip training views and clean/degradation evaluation, rather than claiming an additional degradation-augmented ViT run. ResNet is limited to the documented training, validation and clean tests. The original planned dates remain labeled as planned.

## Figure provenance

The report uses the supplied JPEG-robustness and direction-evidence graphics without redrawing them. Additional copied assets are available for revision. Each pair below was checked to be byte-identical:

| Local report asset | Source |
| --- | --- |
| `fig/recall.png` | `report/slide_figures/fig2_real_vs_generated_recall_en.png` |
| `fig/jpeg_robustness.png` | `report/slide_figures/fig3_jpeg_robustness_en.png` |
| `fig/direction_evidence.png` | `report/slide_figures/fig4b_shortcut_direction_evidence_en.png` |
| `fig/dsp_schematic.png` | `report/slide_figures/fig4a_degradation_schematic_en.png` |

`fig/recall.png` is not embedded because its labels would be too small in one column. Its values are rendered as an editable LaTeX table instead. `fig/dsp_schematic.png` is unused; its points are illustrative, not measured embeddings. The current PDF contains two figures and six tables.

The supplied `fig7_literature_comparison_en.png` is excluded from the report. It mixes published results with this project's smaller subset and different training/preprocessing protocols, without establishing a matched evaluation. A ranked chart or an exact gap to the best paper could imply a controlled comparison that the available records do not support. Related work is instead discussed with citations.

## Details to confirm before final submission

- Replace planned milestone dates with verified completion dates if required. The documented October 19–November 15, 2026 schedule is a plan; November 15 is an internal target, not an established course deadline.
- Recover the DSP implementation/configuration and raw outputs. Document centering of paired differences, decomposition details, the validation objective for selecting the subspace dimension, any feature normalization after projection, and calibration/threshold handling. The current draft avoids specifying unsupported implementation details. Folding the fixed projection into a linear head assumes no nonlinear post-projection normalization.
- Preserve the distinction between the all-seven-degradation diagnostic basis and the JPEG-only intervention basis.
- Recover external manifests, exact source/sample identifiers, condition-level exports and prediction files. The local summary says LAION without a version; the upstream UniversalFakeDetect release acknowledges LAION-400M, but the local sample provenance is not independently established.
- Confirm how many seeds enter the external aggregates and the precise aggregation order. The supplied external summaries do not establish that count. The current draft does not call them three-seed means or invent standard deviations, confidence intervals or statistical significance.
- DSP ablations are described as three-seed means in the supplied presentation, but uncertainty is not supplied. Do not add inferred error bars.
- Keep ResNet scoped to its one clean run. Do not claim all three architectures received the same eight-condition or external evaluation.
- Keep the JPEG-shortcut explanation qualified. Matched compression-history and image-size retraining has not been supplied, so the evidence does not isolate a causal mechanism. Do not interpret sub-percentage-point external differences as reliable gains.
- Validate any new numerical claims against their cited source. In particular, the unseen mean excludes SD1.4; five test pairs share the same 1,000 real images and contain 6,000 distinct images, not 10,000 independent images.
- Review citation metadata, final course naming and any affiliation requested by the course. Do not invent campus, department, address or email information. No end-to-end latency result is currently available.

## Current draft

The verified PDF has six body pages and one reference page, two figures, six tables, and ten bibliography entries. The official CVPR type size and margins are retained. The conclusion follows the team responsibilities and planned timeline.

## Build and check

Run from this template directory with a standard LaTeX installation:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Without `latexmk`, use:

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The output is `main.pdf`. The Codex built-in LaTeX compiler can also compile the existing project when a terminal TeX installation is unavailable. Check for unresolved citations/references and overflow warnings, then inspect every rendered page. Preserve the official CVPR margins, columns and type size. The body must occupy six pages, with references starting on the following page. Do not include this note, unused template examples, rebuttal or supplementary pages in the submission PDF.
