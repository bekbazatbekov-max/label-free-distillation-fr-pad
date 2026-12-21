# How to reproduce each result

All training notebooks run on one NVIDIA T4 (Kaggle or Colab). Inputs: the folder built in README §1
(`celeba2_*`, `sface_teacher_*`). Notebooks export features and logits (`feat_*.npz`, `pad_*.npz`) that the
evaluation scripts read from `eval/features/`; deployed ONNX models go to `eval/models/`.

| Paper item | Produced by | Time (T4) |
|---|---|---|
| Table 1: controlled comparison (rank-1, FRR, IAPMR, PAD metrics, open set) and paired bootstrap | `notebooks/paper3_step8a_fr_only.ipynb` (FR-only student, 3 seeds), `paper3_step5_seeds_kaggle.ipynb` (single network, 3 seeds), `paper3_step6a_pad_controls.ipynb` (ResNet-18 PAD), `paper3_step8f_mnv2_pad.ipynb` (MobileNetV2 PAD) → `eval/final_stats.py` | 6–7 h + 3×2 h |
| Fig. 2: DET curves | `eval/figs.py` (same features) | min |
| Deployment table (YuNet crops, exported models, detection failures rejected) | `paper3_step8g_mnv2_yunet.ipynb` → `eval/export_eval.py` (ONNX FP32/INT8) → `eval/yunet_eval.py` | 2 h + 30 min CPU |
| Training-signal table (ArcFace with labels, 0/47k/145k unlabelled faces, leak-clean, aligned input, native 112 px) | `paper3_step8c_arcface_celeba`, `paper3_step6b_matched_scaling_kaggle`, `paper3_step8e_scaling_seeds`, `paper3_step8b_leak_clean`, `paper3_step8d_aligned`, `paper3_step7_native112_kaggle` → `eval/final_stats.py` | 3–7 h each |
| Fig. 3: unlabelled-face scaling | `eval/figs.py` | min |
| Xeon and i3 latency tables | `benchmark/bench6.py 1` and `bench6.py 2` on the target CPU, with the ONNX files of the release | 10 min |
| LFW check | `notebooks/paper3_lfw_check_v4_fronly.ipynb` | 15 min |

Expected values are in `results/` (e.g. `results/table1_controlled_comparison.json`). Small differences
(±0.2 points) can come from GPU non-determinism and library versions.
