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

Figures 2 and 3 were redrawn at the size they are printed, from the same data as the slide figures (`final_with_ext/summary.csv` and `clip_runs/clip_noaug_dsp/dsp_analysis.json`), with `fig/make_report_figs.py`. The earlier versions were slide graphics scaled down to about half size, so their text printed at roughly 5 pt; the redrawn text is 6 to 7 pt. Figure 2 keeps full text width but is shorter, Figure 3 now fits one column, and both use the report's names C0, C1 and DSP-JPEG. They are 600-dpi PNG files with the original file names, because the template's `.gitignore` excludes PDF files other than `main.pdf`.

Figure 1, the DSP-JPEG pipeline, is drawn in TikZ (`fig/dsp_pipeline.tex`) and contains no data points. `preamble.tex` loads `tikz` for it.

| Local report asset | Source |
| --- | --- |
| `fig/recall.png` | `report/slide_figures/fig2_real_vs_generated_recall_en.png` (byte-identical, unused) |
| `fig/jpeg_robustness.png` | redrawn by `fig/make_report_figs.py`; slide version `report/slide_figures/fig3_jpeg_robustness_en.png` |
| `fig/direction_evidence.png` | redrawn by `fig/make_report_figs.py`; slide version `report/slide_figures/fig4b_shortcut_direction_evidence_en.png` |
| `fig/dsp_schematic.png` | `report/slide_figures/fig4a_degradation_schematic_en.png` (byte-identical, unused) |
| `fig/dsp_pipeline.tex` | TikZ diagram of Section 3.4 |

`fig/recall.png` is not embedded because its labels would be too small in one column. Its values are rendered as an editable LaTeX table instead. `fig/dsp_schematic.png` is unused; its points are illustrative, not measured embeddings.

The supplied `fig7_literature_comparison_en.png` is excluded from the report. It mixes published results with this project's smaller subset and different training/preprocessing protocols, without establishing a matched evaluation. A ranked chart or an exact gap to the best paper could imply a controlled comparison that the available records do not support. Related work is instead discussed with citations.

## Resolved in this revision

- DSP method details are now stated from the implementation (`clip_detector/train_dsp.py`): uncentered second moment of paired differences, eigendecomposition, early stopping on clean validation cross-entropy, selection of k, learning rate and weight decay by validation cross-entropy averaged over the clean view and the family's degraded views, temperature and threshold fitted on clean validation images, projection folded into the head with no normalization.
- The report now states that DSP-JPEG selection used JPEG 90/70/50 validation views, the same strengths as the JPEG test conditions.
- DSP and external results are three-seed means from `final_with_ext/summary.csv`; seed standard deviations are given in captions and the discussion.
- Added Table 5, clean precision, recall, F1 and ECE, because the course outcomes ask for precision and recall.
- Added energy fractions from `dsp_analysis.json` and the validation-only comparison of direction families from `docs/dsp.md`.
- The internal slide citation now points to the project repository. Grommelt et al. is cited as ECCV Workshops 2024, and CNNDetection is cited as the ProGAN source.
- Added Table 4, BA under all eight test conditions for ViT-B/16, C0, C1 and DSP-JPEG, on SD1.4 and the unseen mean. ViT values come from `result/vit-B/16/full/results/summary.csv`, CLIP values from `final_with_ext/summary.csv`; rounding is half-up. ResNet has no perturbation results.
- Added Figure 1, the DSP-JPEG pipeline, and redrew Figures 2 and 3 at print size (see Figure provenance).
- Wording: removed the remaining audit-style phrases ("repository baselines", "not documented", the provenance note in the contributions caption, the subgroup-fairness sentence); the downsampling-plus-blur direction family is called D+B, matching "Down" in Table 4; the author block reads "MAIE5421/ARIN5201 Course Project, Group 11", following the proposal, without the "Technical Report Draft" line.
- Related work has a new paragraph, Subspace projection, relating DSP to INLP (ACL 2020), LEACE (NeurIPS 2023), Effort (ICML 2025) and NS-Net (arXiv 2508.01248, 2025): DSP uses the same linear projection but targets processing history, estimates the subspace without labels from paired clean/degraded features, keeps the encoder frozen and removes only validation-selected directions. Bibliography metadata was checked against the ACL Anthology, NeurIPS and PMLR pages and arXiv. To keep spare space on page 6, two redundant sentences were shortened and Tables 7 and 8 use footnote size.
- Tables 1 and 3 now fit one column, with the same values. Figure 2 is placed at the start of Section 5 so that it floats to the top of page 4, which keeps the floats from crowding page 5.

## Still to do before final submission

- Commit the DSP code, external manifests, evaluation scripts and `final_with_ext` results to the repository; the report now says they are released there.
- Replace planned milestone dates with actual dates if required. Team contributions were updated separately.
- Keep ResNet scoped to its one clean run, and keep the JPEG-shortcut explanation qualified: no matched-format/size retraining has been run.
- Review citation metadata. No end-to-end latency result is available.

## Current draft

The PDF has six body pages and one reference page, three figures, eight tables, and fifteen bibliography entries. The official CVPR type size and margins are retained. The forced page breaks before the discussion and team sections were removed so the body fits six pages. Line breaks differ slightly between TeX installations, so the body keeps spare space on page 6: with TeX Live 2023 it still fits six pages after adding 14 blank lines to the introduction. After any edit, check that page 7 starts with References.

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
