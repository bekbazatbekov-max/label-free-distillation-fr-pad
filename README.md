# Label-free distillation of a CPU-efficient face embedding for real-time face recognition with presentation attack detection

Code, data-preparation scripts, subject lists, trained models and result files for the article by
B. Bazatbekov, Z. Duisebekov, A. Aitimov and A. Bogdanchikov (SDU University, Kaskelen, Kazakhstan).

A ResNet-18 is trained **without identity labels** to reproduce the embedding of the SFace face-recognition network
(OpenCV model zoo) on CelebA-Spoof and on unlabelled CelebA faces, and is paired with a MobileNetV2 presentation
attack detection (PAD) network. Everything needed to repeat the experiments is in this repository, except the two
public face data sets, whose licences forbid redistribution; scripts rebuild the exact subsets from the official files.

## 1. Data
| Data set | Where to get it | What we use |
|---|---|---|
| **CelebA-Spoof** (Zhang et al., ECCV 2020) | official release: https://github.com/ZhangYuanhan-AI/CelebA-Spoof (non-commercial research licence) | 3,000 subjects, 35,288 images, listed in `splits/images.csv` |
| **CelebA** (Liu et al., ICCV 2015) | official site https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html; the notebooks stream the same images from the Hugging Face copy `flwrlabs/celeba` | unlabelled faces of the train split; every image of an identity that also appears in the test subjects is removed (see the notebooks) |
| **LFW** (external check) | http://vis-www.cs.umass.edu/lfw/ | standard 6,000-pair protocol |

Rebuild the CelebA-Spoof subset and the teacher embeddings (CPU, about 1–2 h):
```
pip install -r requirements.txt
python data/build_celeba_spoof_subset.py <path to CelebA-Spoof archive.zip or unpacked folder> --out data/celeba2
python data/make_sface_teacher.py data/celeba2
```
This writes `celeba2_frames_part{1,2,3}.bin`, `celeba2_meta.csv` and `sface_teacher_{0..3}.npz`, the inputs of all
notebooks (on Kaggle: upload the folder as a private data set named `celeba2-pad`). `data/celeba_extract_cond.py` is the
script that originally selected the 3,000 subjects (seed 2027) and is kept for provenance.

`splits/subjects_split.csv` gives the train / devel / test assignment by subject (2,100 / 300 / 600); the code
recomputes it with `numpy.random.default_rng(0)` (70 / 10 / 20 %).

## 2. Trained models (GitHub Release `v1.0`)
| File | Model |
|---|---|
| `fro_s{0,1,2}_student.pt` | FR-only distilled ResNet-18 (PyTorch, three seeds) |
| `fro_s0.onnx`, `fro_s0_int8.onnx` | deployed FR student, FP32 and static INT8 (QDQ, per channel), resizing inside the model |
| `pad_mnv2y_s{0,1,2}.pt`, `mnv2y_s0.onnx` | MobileNetV2 PAD network trained on YuNet crops |
Licence of the weights: CC BY-NC 4.0 (derived from data under non-commercial licences).

## 3. Reproducing the paper
See **`REPRODUCE.md`**: one row per table and figure, with the notebook or script that produces it and the run time.

## 4. Contents
| Folder | What |
|---|---|
| `data/` | rebuild of the CelebA-Spoof subset, SFace teacher embeddings, original selection script |
| `notebooks/` | training on one T4 GPU (Kaggle or Colab); each notebook states its inputs and outputs in its first cell |
| `eval/` | metrics (`lib.py`: ISO/IEC 30107-3 PAD metrics, rank-1, FRR, IAPMR, open-set FNIR@FPIR), Table 1 and paired bootstrap (`final_stats.py`), ONNX export and INT8 quantization (`export_eval.py`), deployment evaluation on detector crops (`yunet_eval.py`), figures (`figs.py`) |
| `benchmark/` | `bench6.py`: per-stage, parallel and pipelined CPU latency with ONNX Runtime |
| `splits/` | subject split and image list |
| `results/` | numbers reported in the paper (JSON / CSV) for checking a re-run |

## 5. Requirements
Python 3.10–3.12, `requirements.txt`. Training: PyTorch ≥ 2.1 and torchvision on a GPU (one NVIDIA T4 is enough).
Benchmark: ONNX Runtime ≥ 1.18 and OpenCV ≥ 4.8 on CPU.

## Licence
Code: MIT (`LICENSE`). Model weights: CC BY-NC 4.0. The data sets keep their own licences.
