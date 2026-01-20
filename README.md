# BehaviorGuard Mitigation 

BehaviorGuard: Online Backdoor Defense for Deep Reinforcement Learning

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

# BehaviorGuard Mitigation 

BehaviorGuard: Online Backdoor Defense for Deep Reinforcement Learning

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

