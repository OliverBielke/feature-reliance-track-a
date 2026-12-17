# Track A – running the authors' code

## Original code
- Repo: https://github.com/tomburgert/feature-reliance
- Commit: bdb101b06bef26a0226cd44d74b54709be960565 (2025-09-25, "Update README.md")
- Tag in this fork: `original-release`

## Environment
- Machine/GPU: Kaggle notebook, Tesla T4 (accelerator "GPU T4 x2"; the authors' code only uses one GPU)
- Python / torch / torchvision / CUDA: 3.11.18 / 2.4.0+cu121 / 0.19.0+cu121 / CUDA 12.1 wheels
- Kaggle's default Python is 3.13, too new for the pinned versions (no torch 2.4.0 wheel, pandas 2.2.2 fails to build), so the authors' requirements are installed in a separate Python 3.11 venv made with uv
- Exact package versions: `env_track_a.txt` (via `uv pip freeze`)
- Date set up: 2026-12-11
- Caltech101: torchvision 0.19's download (Google Drive) returns 404 (found 2026-12-15). The `*_multi` notebooks download `caltech-101.zip` from Caltech's official record (data.caltech.edu/records/mzrjq-6wc02, md5 3138e1922a9193bfa496528edbbc45d0, the source newer torchvision versions use), unpack it to the layout torchvision 0.19 expects, and check 101 classes / 8677 images. They print whether the inner archives' md5 match the ones torchvision 0.19 expected
- Evaluation also needs `pyarrow` (pinned 17.0.0): `logging.track_test_probs=true` writes Parquet files, but `pyarrow` is not in the authors' `requirements.txt`

## Deviations from the original code
| Date | File | Change | Why |
|------|------|--------|-----|
| 2026-12-11 | conf/datasets.yaml | root_path of the 6 natural-image datasets → /tmp/datasets | Hardcoded to the authors' server; Kaggle path |
| 2026-12-11 | reliance_protocol.py:26 | params.cuda_no 5 → 0 | Hardcoded GPU index; Kaggle has GPU 0 |
| 2026-12-11 | config.py, training.py | New option `model.init_weights` (default `authors` = original behaviour). With `torchvision_v1`, fine-tuning starts from torchvision ResNet50 `IMAGENET1K_V1` instead of the authors' own ImageNet-from-scratch checkpoint; loading fails loudly unless only `fc` is missing | Authors' ImageNet checkpoint is not published. Paper (Table 12) trained it from scratch with RRC+flip only; torchvision V1 uses a similar simple recipe, unlike timm's default `resnet50.a1_in1k` (ResNet Strikes Back A1, heavy augmentation). Affects every CV fine-tuning run and the ImageNet curve |
| 2026-12-13 | reliance_protocol.py | New `--extra` (Hydra overrides appended to every `test.py` call) and `--seeds` (default `[1]` = original) | The driver hardcodes all test.py settings: needed to pass `params.num_workers` (speed), `logging.track_test_probs=true` (per-image probabilities for bootstrap CIs) and to repeat randomized suppressions over 3 seeds |
| 2026-12-16 | test.py | `dm.setup()` → `dm.setup('test')` when `params.dataset == imagenet` (other datasets unchanged) | Without a stage the ImageNet datamodule also builds the train split, which needs the full ImageNet training set (~140 GB) |
| 2026-12-16 | conf/datasets.yaml | imagenet root_path → /tmp/datasets/imagenet | Hardcoded to the authors' server; Kaggle path |
| 2026-12-16 | base.py `chunk_wise_metric_calculation` | Test-metric chunk size capped at `4e8 // (8 * num_classes**2)` (ImageNet: 50 instead of 1000; all other datasets unchanged at 1000) | With `deterministic=True` torchmetrics replaces `torch.bincount` by a [chunk, num_classes²] int64 table: ~8 GB per update for 1000 classes → CUDA OOM on the T4. Metrics accumulate counts over chunks, so results are identical |
| 2026-12-16 | kaggle/track_a_eval_imagenet.ipynb (no change to the authors' code) | ImageNet line: torchvision ResNet50 `IMAGENET1K_V1`, no fine-tuning, saved as a checkpoint at the path `test.py` expects; evaluated on a 10k subset of the ImageNet validation set (10 images per class, seed 0, list saved as `imagenet_val_subset.csv`) built from Kaggle's ImageNet Object Localization Challenge data | The authors' ImageNet-from-scratch model is not published; torchvision V1 is also trained from scratch with a simple recipe and is our fine-tuning init. 10k subset as planned in the project proposal (authors' code uses all 50k) |
| 2026-12-17 | conf/datasets.yaml | root_path of the 5 MedMNIST datasets → /tmp/datasets/<dataset> | Hardcoded to the authors' server; Kaggle path |
| 2026-12-17 | config.py, base.py | New option `optimizer.scheduler_interval` (default `step` = original behaviour: scheduler stepped after every optimizer step). With `epoch`, the scheduler is stepped once per epoch in `on_train_epoch_end` (timm `cosine` unaffected) | Needed for the MI recipe (Table 12: StepLR (3)), see observation below. Only used where a run states `scheduler_interval=epoch`; all CV runs so far used the default |
| 2026-12-17 | kaggle/track_a_train_mi.ipynb (no change to the authors' code) | MI training notebook: ResNet50 from scratch, Table 12 MI settings (50 epochs, batch 64, AdamW lr 1e-3, wd 1e-5, `step_lr` with `steps=3`, RRC+HF), seed 1; two datasets in parallel on Kaggle's 2 T4s (one process per GPU via `params.cuda_no`); `num_workers=2` (speed only) | One Kaggle session for Blood/Derma/RetinaMNIST |

## Observations: authors' code vs paper (not changed, Track A runs the code as-is)
| File | Observation | Possible effect |
|------|-------------|-----------------|
| base.py `optimizer_step` | `lr_scheduler.step()` is called after every optimizer step (batch), not every epoch, so `CosineAnnealingWarmRestarts(T_0=10)` restarts every 10 *batches*. Paper (App. K.2) states T0 = 10 *epochs* | LR schedule during training/fine-tuning differs from the paper's description |
| transform.py `get_transform` | `if 'resize':` is always true, so a `Resize(224)` is appended after every transform in the list | Mostly a no-op at 224×224, but an extra resize after e.g. RRC |
| data/computer_vision/flowers.py | `Flowers102(...)` is created without `download=True`, despite the README saying the CV datasets download automatically | Must pre-download the data |
| training.py | Fine-tuning starts from the authors' own, unpublished ImageNet checkpoint; the paper only says "IN-1k" weights | Published code cannot reproduce the CV results without that checkpoint (see deviations) |
| base.py `optimizer_step` + `configure_optimizers` (`step_lr`) | StepLR uses `step_size = int(max_epochs / steps)` and `gamma = 0.1`, and is stepped every *batch* (same mechanism as above). For the MI setting (50 epochs, steps=3) the LR is divided by 10 every 16 batches: ~1e-14 after epoch 1 on BloodMNIST (187 batches/epoch), ~1e-4 after epoch 1 on RetinaMNIST (17 batches) | Training effectively stops within the first epoch. Hard to reconcile with the paper's MI accuracies (Table 7, e.g. BloodMNIST val accmac 0.987), so the paper's MI models were probably not trained with per-batch stepping. Also affects the CV from-scratch recipe (StepLR (4)), which we don't run |
| data/medical_imaging/*.py | `MedMNIST(..., download=False)` | Must pre-download the `.npz` files |
| conf/datasets.yaml, base.py | RetinaMNIST is `ordinal_regression`, but the code treats it exactly like `single_label` (cross-entropy, argmax); it only adds Cohen's kappa as a metric | No ordinal loss or head |

## Runs
| Date | Dataset | Model | Command | Result / notes |
|------|---------|-------|---------|----------------|
| 2026-12-13 | flowers102 | resnet50 (init: torchvision IMAGENET1K_V1) | `kaggle/track_a_train.ipynb`, Kaggle version 2, 100 epochs, Table 12 fine-tuning settings, track-a commit 683d3fe | Best val_accmac 0.9294 at epoch 99 (last epoch; val loss still decreasing), final train_accmac 0.999. Files: `results/flowers102_resnet50_v2/`; checkpoint in `../track_a_runs/flowers102_resnet50_v2/` |
| 2026-12-15 | flowers102 | resnet50 (v2 checkpoint above) | `kaggle/track_a_eval.ipynb`, all 13 CV suppression protocols via `reliance_protocol.py`, seed 1, `--extra params.num_workers=4 params.batch_size=64 logging.track_test_probs=true`, track-a commit 70eb992 | 69/69 test runs completed, no errors. Clean test accmac 0.9087. Strongest settings (rel. acc. = (A−1/C)/(A_orig−1/C)): patch shuffle g=16 0.04, bilateral d=14/σc=200 0.48, Gaussian σ=2.33 0.50, NL-means h=25 0.47, grayscale 0.60, channel shuffle 0.65. Files: `../track_a_runs/flowers102_resnet50_v2_eval_seed1/` (summary + `relative_accuracy_flowers102_resnet50.csv`, per-image probs in `tracking_test.parquet`) |
| 2026-12-15 | oxfordiiitpet, stl10, caltech101 | resnet50 (init: torchvision IMAGENET1K_V1) | `kaggle/track_a_train_multi.ipynb`, Kaggle version 1, 100 epochs, Table 12 fine-tuning settings, seed 1, track-a commit c9849a8 | All 3 ok (status_train.csv). Best val accmac/accmic vs paper Table 7: STL10 0.982/0.982 (paper 0.980/0.980, ep 21), Pets 0.926/0.926 (paper 0.940/0.940, ep 43), Caltech101 0.926/0.954 (paper 0.952/0.970, ep 61). Training 96 / 68 / 132 min. Caltech101 downloaded from data.caltech.edu; inner archives md5-identical to torchvision 0.19's. Files: `../track_a_runs/oxfordiiitpet_stl10_caltech101_resnet50_v1/` |
| 2026-12-16 | caltech101, oxfordiiitpet, stl10 | resnet50 (v1 multi-train checkpoints above) | `kaggle/track_a_eval_multi.ipynb`, all 13 CV suppression protocols via `reliance_protocol.py`, seed 1, `--extra params.num_workers=4 params.batch_size=64 logging.track_test_probs=true`, track-a commit 5b5d819 | All 3 ok, 69/69 results each (status_eval.csv); 30 / 65 / 148 min. Clean test accmac: Caltech101 0.934, Pets 0.924, STL10 0.973. Rel. acc. at strongest setting (patch shuffle g=16 / bilateral d=14,σc=200 / grayscale α=1): Caltech101 0.03 / 0.83 / 0.94, Pets 0.03 / 0.67 / 0.90, STL10 0.01 / 0.87 / 0.97 (Flowers102: 0.04 / 0.48 / 0.60). Files: `../track_a_runs/oxfordiiitpet_stl10_caltech101_resnet50_v1_eval_seed1/`; figures: `../track_a_runs/figures/` (made with `analysis/plot_reliance_curves.py`) |
