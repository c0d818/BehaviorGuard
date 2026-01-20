# BehaviorGuard Mitigation 

BehaviorGuard: Online Backdoor Defense for Deep Reinforcement Learning

## Download large artifacts (Releases)

This repository tracks **code only**. Due to GitHub size limits (and LFS quota), large artifacts
(models/checkpoints/logs and the MARL package) are provided as **Release assets**.

1) Go to the **Releases** page of this repository and download:
- `models_logs.zip` (contains `pretrained/`, `clean/`, `drift_logs/`)
- `BehaviorGuard_MARL.zip` (contains `BehaviorGuard_MARL/`)
- *(Optional)* `roms.zip` (contains `atari_roms/`)

2) Unzip all files into the repository root so that you have:

```text
BehaviorGuard/
  pretrained/
  clean/
  drift_logs/
  BehaviorGuard_MARL/
  atari_roms/  

## Requirements
- Python, TensorFlow, numpy, opencv-python, tqdm, gym/gymnasium, ale-py, Pillow
- Atari ROMs under `atari_roms/`

## Generate per-step drift from a checkpoint
```bash
python collect_baseline.py --folder <run_dir> --index <ckpt_step> --env <game> --steps 2000000 --out-dir <out_dir>
```
Notes:
- `<run_dir>` must contain `args.json` and a `checkpoints/` folder.
- Output includes `per_step_drift.npy`.

## Run drift guard mitigation (checkpoint-based)
```bash
python BehaviorGuard.py --folder <run_dir> --index <ckpt_step> --drift-log <path_to_per_step_drift.npy> \
  --guard-prob 0.5 --guard-mismatch-thresh 3 --window 5
```



