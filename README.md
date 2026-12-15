# Label-free distillation of a CPU-efficient face embedding for real-time face recognition with presentation attack detection

Code accompanying the manuscript submitted to the *Journal of Real-Time Image Processing*
(B. Bazatbekov, Z. Duisebekov, A. Aitimov, A. Bogdanchikov — SDU University, Kazakhstan).

A ResNet-18 is trained without identity labels to reproduce the embedding of the SFace face-recognition network
(OpenCV model zoo) on CelebA-Spoof and unlabelled CelebA faces, and is paired with a MobileNetV2 presentation
attack detection (PAD) network. The repository contains the training notebooks, the evaluation code,
the CPU benchmark and the subject split. **It contains no images and no third-party data.**

## Data (not included)
* **CelebA-Spoof** and **CelebA** must be obtained from their authors under their non-commercial research licences.
  They cannot be redistributed here.
* `splits/subjects_split.csv` — the 3,000 CelebA-Spoof subjects used and their train / devel / test assignment
  (2,100 / 300 / 600 subjects).
* `splits/images.csv` — the 35,288 CelebA-Spoof image paths used (subject id, attack type).
* The notebooks expect the images packed as `celeba2_frames_part{1,2,3}.bin` (112×112 JPEG crops, see the first
  data cell of any notebook for the format) plus `celeba2_meta.csv`, and the SFace teacher embeddings
  `sface_teacher_{0..3}.npz`.

## Contents
| Folder | What |
|---|---|
| `notebooks/` | Training (Colab / Kaggle, one T4 GPU). `step5`: single network (3 seeds); `step6a`: ResNet-18 PAD and λ=0 control; `step6b`, `step8e`: unlabelled-face ablation; `step7`: native 112-px student; `step8a`: **FR-only distilled student**; `step8b`: leakage-cleaned rerun; `step8c`: ArcFace with CelebA identity labels; `step8d`: aligned input; `step8f`: MobileNetV2 PAD; `step8g`: **MobileNetV2 PAD trained on YuNet crops**; `lfw_check`: LFW evaluation. |
| `eval/` | `lib.py` (ISO/IEC 30107-3 PAD metrics, rank-1, FRR, IAPMR, open-set FNIR@FPIR), `final_stats.py` (Table 1, paired bootstrap), `export_eval.py` (ONNX export with in-model resize, INT8 quantization), `yunet_eval.py` + `ylib.py` (deployment evaluation on detector crops), `figs.py` (figures). |
| `benchmark/` | `bench6.py`: per-stage, parallel and pipelined CPU latency with ONNX Runtime (`python bench6.py [threads]`). |
| `splits/` | Subject split and image list. |

## Requirements
Python 3.10–3.12, see `requirements.txt`. Training: PyTorch + torchvision on a GPU. Benchmark: ONNX Runtime and
OpenCV ≥ 4.8 (YuNet, SFace) on CPU.

## Licence
Code: MIT (see `LICENSE`). Trained weights, if released, are derived from data under non-commercial licences and
may only be used for non-commercial research (CC BY-NC 4.0).

## Citation
To be added after publication.
