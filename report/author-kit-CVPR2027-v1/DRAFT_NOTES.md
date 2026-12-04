# Internal notes for report finalization

This file supports revision of the English course-report draft. It is not included in `main.tex` or the PDF. Paths below are relative to the `Final_Project/` directory unless stated otherwise.

## Source mapping

| Report material | Primary evidence |
| --- | --- |
| Six-page CVPR body, references excluded; mandatory team roles and timeline | `MAIE5421_CourseProject_Guidelines.pdf`, p. 1; AI-image-detection requirements on p. 7 |
| Names, proposal scope and planned dates | `Proposal_v2.pdf`; assigned roles in `六人分工与周计划.md` |
| Final data counts, classes, split protocol | `robust-ai-image-detection/manifests/splits_v1/` and data-preparation code; final 28,400-image training subset supersedes the proposal's approximate 40,000-image target |
| ResNet settings and clean results | `robust-ai-image-detection/resnet/`, especially `results/shared28400_seed0/training/` and `test/` |
| CLIP settings, metrics and calibration | `robust-ai-image-detection/clip_detector/`, `common/`, `results/clip/summary.csv` and `docs/clip_results.md` |
| Frozen ViT settings and three-seed results | `robust-ai-image-detection/result/vit-B/16/`, especially `full/results/` |
| Paired-feature diagnostics, DSP ablations, external results | `补充数据/数据总结.md`, `AI_Image_Detection_Team11_v2.pptx` and accompanying presentation script; these supplement the repository metrics |
| Agreed interpretation and reproducibility boundaries | `report/experiment_readiness_summary.md` |

The supplied summaries support reporting DSP and external experiments as completed team experiments. Their absent code and raw exports are reproducibility gaps, not a reason to relabel the provided experiments as unperformed. Repository documentation can predate these supplements.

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

- Confirm actual individual contributions, particularly ownership of the later ViT and DSP additions. The current role table comes from the assigned six-person plan.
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
