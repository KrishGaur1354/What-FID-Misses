# What-FID-Misses

**What FID Misses: Physical Plausibility of Quantized Text-to-Motion Generation on Edge Devices**

- This is the official PyTorch implementation of the paper.
- Submitted to the *IEEE Internet of Things Journal* (under review). The paper link and DOI will be added on publication.
- The study quantizes [Light-T2M](https://github.com/qinghuannn/light-t2m) (a Mamba diffusion text-to-motion generator) and [MoGenTS](https://github.com/weihaosky/mogents), and runs Light-T2M on a Jetson Orin Nano with TensorRT.

## Abstract

Reduced-precision text-to-motion generators on IoT and edge devices are usually evaluated by Fréchet inception distance (FID) and R-precision. These clip-level metrics can miss changes in bone length, foot sliding and floor penetration. We study Light-T2M, a Mamba diffusion denoiser, on a Jetson Orin Nano and in simulation, pairing a physics panel clip by clip with full precision on HumanML3D and KIT-ML. Among configurations FID would accept, FID can prefer the physically worse motion or fail to separate it. On KIT-ML, simulated 8-bit activations lower FID from 0.174 to 0.131 while raising jerk by 171%; on HumanML3D, the TensorRT FP16 engine raises jerk by 15% with FID nearly unchanged (0.087 against 0.090). Where FID registers damage, it underweights it: under 4-bit GPTQ weights penetration rises 4.9-fold while FID (4.2× its own FP32) stays below several published generators'. Damage enters where the motion is written: the output head for weights and, for 8-bit activations and FP16, the last sampler step, where classifier-free guidance amplifies jitter. An 8-bit head restores bone lengths under 4-bit GPTQ weights. Gating the last step removes FP16's added jerk, while 8-bit activations also need half precision on the last two steps. With locked clocks and a precomputed sampler, the gated FP16 denoiser is 1.68× faster than full precision. On MoGenTS, a token generator 47 times larger, keeping its vector-quantized decoder in FP16 removes the damage.

<p align="center">
  <img src="assets/overview.png" width="900" alt="Overview: Light-T2M's 10-step sampler, where precision is reduced, and the physics panel">
</p>

## Table of Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Dataset](#dataset)
- [Usage](#usage)
- [Configuration](#configuration)
- [Repository Layout](#repository-layout)
- [Results](#results)
- [Output Examples](#output-examples)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Requirements

- Python 3.10+
- Conda 23.5.0+
- CUDA 12.1 (needed for generation: Light-T2M's Mamba kernels are CUDA-only; the physics panel, the tests and the ONNX export run on the CPU)
- PyTorch 2.2.2 with torchvision 0.17.2
- An NVIDIA GPU (the paper used one H100 per job)
- For the device measurements: a Jetson Orin Nano Super (JetPack 6, TensorRT 10) and, optionally, a Raspberry Pi 5

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/KrishGaur1354/What-FID-Misses.git
cd What-FID-Misses

# 2. Create and activate conda environment
conda create --name what-fid-misses python=3.10
conda activate what-fid-misses

# 3. Install PyTorch with CUDA 12.1
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121

# 4. Install Python dependencies
pip install -r requirements.txt

# 5. Clone Light-T2M into vendor/ and build its Mamba kernels
git clone https://github.com/qinghuannn/light-t2m.git vendor/light-t2m
pip install git+https://github.com/openai/CLIP.git
pip install causal-conv1d==1.3.0.post1
pip install -e vendor/light-t2m/mamba/

# 6. Copy Light-T2M's released checkpoints and evaluator files into vendor/light-t2m
#    (see the Light-T2M README): checkpoints/{hml3d,kit}.ckpt, deps/{glove,t2m_guo}
```

**CPU only (ONNX export and laptop checks).** Light-T2M's Mamba imports CUDA kernels. To load the model on a CPU, copy the shim and apply the import guard in `lightt2m_patch/`:

```bash
cp lightt2m_patch/cpu_compat.py vendor/light-t2m/
git -C vendor/light-t2m apply ../../lightt2m_patch/mamba_cpu_import.patch
```

**MoGenTS (optional).** `tools/mogents_gen.py` runs inside a MoGenTS checkout in `vendor/mogents` with that project's own environment and checkpoints.

Check the installation (CPU, no data needed):

```bash
python -m pytest tests -q
python main.py --demo
```

## Dataset

The experiments use [HumanML3D](https://github.com/EricGuo5513/HumanML3D) and [KIT-ML](https://motion-annotation.humanoids.kit.edu/dataset/), as processed in the HumanML3D repository. **This repository contains no dataset motion.** HumanML3D is built from AMASS, whose license does not allow redistribution: obtain both datasets from their original sources and process them with the HumanML3D scripts.

Point the scripts at the processed folders with `HML` (for example `HML=/data/HumanML3D/HumanML3D`) and `KIT`. Calibration takes captions and clip lengths from the **train** split only; every reported number is on the test split. For data-free calibration, `tools/calibrate.py --source prompts` uses `configs/calib_prompts.txt`, captions written by hand for this project.

## Usage

### Weight quantization (HumanML3D)

```bash
# GPTQ at 6, 5 and 4 bits (calibration seed 0), plus the 5.57x mixed-precision allocations
sh quantize_hml3d.sh
```

### Evaluation

```bash
# Standard metrics (20 replications) and the physics panel (first 3) on the 4,648 test clips,
# FP32 and every quantized checkpoint in the same run, paired clip by clip
sh eval_hml3d.sh

# 8-bit activations, the last-step guidance gate and the half-precision recipe
sh eval_act_gate.sh

# KIT-ML: the same evaluation on the KIT-ML test split
DATASET=kit sh eval_hml3d.sh
```

Each run writes `summary.json` (means and intervals per checkpoint), `guo_by_rep.json` (standard metrics per replication) and `per_clip.csv` to `$OUT`. A direct call looks like this:

```bash
python tools/eval_biomech.py --lt2m vendor/light-t2m --hml $HML \
    --ckpt FP32=vendor/light-t2m/checkpoints/hml3d.ckpt \
    --ckpt W4=vendor/light-t2m/checkpoints/quant/hml3d_gptq_w4.ckpt \
    --reps 20 --bio-reps 3 --no-roundtrip --no-fk --out results/eval
```

> `per_clip.csv` also holds rows for the real test motion, and `--save-joints` writes real joints to `<out>/joints_gt/`. Both are dataset motion: keep them where the dataset is licensed to be.

### Jetson Orin Nano

```bash
# On the laptop (CPU): export the denoiser and record a reference sampling run
python tools/export_onnx.py --frames 196 --out results/onnx/denoiser_fixed.onnx
python tools/trt_check.py make-pack --onnx results/onnx/denoiser_fixed.onnx --out results/onnx/trt_pack.npz

# On the Jetson: build the engines, check them against PyTorch, then time them with power logging
sh jetson_bench.sh
```

`jetson/measure.py` logs the board's power rails while a command runs and subtracts an idle baseline; the paper's timings use `jetson_clocks`, MAXN_SUPER, the desktop switched off and the precomputed sampler (`--sampler fixed`).

### Physics panel on your own motion

`main.py` scores generated joint positions with the physics panel, alone or against a reference:

```bash
python main.py --input motion.npy                       # one clip, (T, 22, 3), HumanML3D joints
python main.py --input w4.npz --reference fp32.npz      # paired change, same clips in the same order
python main.py --demo                                   # a synthetic clip, no data needed
```

### `main.py` CLI Reference

| Argument | Description |
|---|---|
| `--input PATH` | Generated joints: `.npy` with one clip (T, J, 3), or `.npz` with one array per clip |
| `--reference PATH` | Joints of the reference configuration (usually FP32) for the same clips; reports the change in % |
| `--dataset {hml3d,kit}` | Skeleton of the joints (default `hml3d`); KIT-ML joints are converted to metres |
| `--demo` | Score a seeded synthetic clip instead of `--input` |
| `--output PATH` | Also write the report as JSON |

## Configuration

The shell scripts read their settings from environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `LT2M` | `vendor/light-t2m` | Light-T2M checkout with its checkpoints and `deps/` |
| `HML` | (required) | Processed HumanML3D (or KIT-ML) folder |
| `DATASET` | `hml3d` | `hml3d` or `kit` |
| `OUT` | `results/<script>` | Output folder |
| `SEED` | `0` | Calibration seed (the paper repeats 0, 1 and 2) |
| `N_CALIB` | `512` | Calibration clips from the train split |
| `REPS` / `BIO_REPS` | `20` / `3` | Replications of the standard metrics / of the physics panel |
| `WORKERS` | CPU count − 1 | Processes for the physics panel |

The physics panel (`haarq/biomech.py`) reports bone-length violations (`bls_violation_rate`, a bone more than 5% from its clip mean), average jerk (`avg_jerk`, m/s³), contact-based and height-based foot sliding (`foot_sliding`, `foot_sliding_h`, m/s) and ground penetration (`ground_penetration`). `haarq/biomech.py` also implements the BioVAE protocol (`biovae_metrics`) used for the cross-paper comparison.

## Repository Layout

| Path | Contents |
|---|---|
| `haarq/` | Quantizers (max-abs, GPTQ, AWQ, AdaRound, BRECQ, mixed precision), simulated activation quantization, guidance gating, half-precision steps, the physics panel and statistics |
| `tools/` | Command-line programs: calibration, checkpoint quantization, sensitivity screens, evaluation, ONNX and TensorRT checks, edge runs, analyses behind the tables |
| `jetson/` | Engine building, timing and power measurement on the Jetson |
| `tests/` | Unit tests (CPU, no data) |
| `lightt2m_patch/` | CPU shim and import guard for running Light-T2M without CUDA |
| `configs/` | Hand-written calibration captions |

## Results

`results_hml3d.csv` and `results_jetson.csv` hold the main numbers of the paper (HumanML3D test set): FID, and the change of each physics measure against FP32 under the same schedule.

| Configuration | FID | Bone length | Jerk | Foot sliding | Penetration |
|---|---|---|---|---|---|
| FP32 | 0.037 | 0.129 | 83.4 m/s³ | 0.621 m/s | 0.97 mm |
| GPTQ W6 | 0.044 | +8% | +1% | +2% | +2% |
| GPTQ W4 | 0.154 | +67% | +2% | +20% | +395% |
| W8A8, all steps | 0.665 | +132% | +611% | +263% | +400% |
| W8A8 steps 1–8, half 9–10, gated | 0.076 | +11% | +3% | +1% | +21% |

| Jetson Orin Nano engine | ms / motion | J / motion | FID | Jerk |
|---|---|---|---|---|
| FP32 | 224 | 2.84 | 0.090 | – |
| FP16 | 134 | 1.49 | 0.087 | +14.7% |
| FP16, guidance off on step 10 | 133 | 1.49 | 0.089 | +0.7% |

## Output Examples

### Output videos

<p align="center">
  <img src="assets/output_gallery.gif" width="720" alt="Twelve Light-T2M generations from hand-written prompts, played together">
</p>

Light-T2M (FP32) generations of 12 prompts written for this project, 196 frames (9.8 s at 20 fps), two noise seeds each. The videos are in `output_examples/videos/` and the generated joint positions, (196, 22, 3) in HumanML3D's joint order, in `output_examples/motions/`. Score any of them with the physics panel:

```bash
python main.py --input output_examples/motions/02_runs_jumps_over_obstacle_lands_both_feet_seed0.npy
```

| # | Prompt | Seed 0 | Seed 1 |
|---|---|---|---|
| 1 | a person walks forward, stops, then turns around and walks back | [mp4](output_examples/videos/01_walks_forward_stops_turns_around_and_walks_back_seed0.mp4) | [mp4](output_examples/videos/01_walks_forward_stops_turns_around_and_walks_back_seed1.mp4) |
| 2 | a person runs quickly, jumps over an obstacle, and lands on both feet | [mp4](output_examples/videos/02_runs_jumps_over_obstacle_lands_both_feet_seed0.mp4) | [mp4](output_examples/videos/02_runs_jumps_over_obstacle_lands_both_feet_seed1.mp4) |
| 3 | a person crouches down, picks something up, stands up, and waves | [mp4](output_examples/videos/03_crouches_picks_up_stands_and_waves_seed0.mp4) | [mp4](output_examples/videos/03_crouches_picks_up_stands_and_waves_seed1.mp4) |
| 4 | a person kicks with the right leg then spins to the left | [mp4](output_examples/videos/04_kicks_right_leg_then_spins_left_seed0.mp4) | [mp4](output_examples/videos/04_kicks_right_leg_then_spins_left_seed1.mp4) |
| 5 | a person sits down, crosses their legs, then stands back up | [mp4](output_examples/videos/05_sits_crosses_legs_then_stands_up_seed0.mp4) | [mp4](output_examples/videos/05_sits_crosses_legs_then_stands_up_seed1.mp4) |
| 6 | a person walks in a circle while raising both arms above their head | [mp4](output_examples/videos/06_walks_in_circle_raising_both_arms_seed0.mp4) | [mp4](output_examples/videos/06_walks_in_circle_raising_both_arms_seed1.mp4) |
| 7 | a person jogs forward then suddenly stops and steps backward twice | [mp4](output_examples/videos/07_jogs_forward_stops_steps_backward_twice_seed0.mp4) | [mp4](output_examples/videos/07_jogs_forward_stops_steps_backward_twice_seed1.mp4) |
| 8 | a person throws a ball with the right hand then claps | [mp4](output_examples/videos/08_throws_ball_right_hand_then_claps_seed0.mp4) | [mp4](output_examples/videos/08_throws_ball_right_hand_then_claps_seed1.mp4) |
| 9 | a person dances by swaying side to side and clapping to a rhythm | [mp4](output_examples/videos/09_dances_swaying_side_to_side_clapping_seed0.mp4) | [mp4](output_examples/videos/09_dances_swaying_side_to_side_clapping_seed1.mp4) |
| 10 | a person walks up stairs then waves with the left hand | [mp4](output_examples/videos/10_walks_up_stairs_waves_left_hand_seed0.mp4) | [mp4](output_examples/videos/10_walks_up_stairs_waves_left_hand_seed1.mp4) |
| 11 | a person does a jumping jack then bends down to touch their toes | [mp4](output_examples/videos/11_jumping_jack_bends_to_touch_toes_seed0.mp4) | [mp4](output_examples/videos/11_jumping_jack_bends_to_touch_toes_seed1.mp4) |
| 12 | a person staggers as if losing balance then steadies and stands still | [mp4](output_examples/videos/12_staggers_loses_balance_then_steadies_seed0.mp4) | [mp4](output_examples/videos/12_staggers_loses_balance_then_steadies_seed1.mp4) |

### Quantized configurations on one test caption

<p align="center">
  <img src="output_examples/qualitative_fighting.png" width="900" alt="One HumanML3D test caption generated by four configurations">
</p>

One test caption ("a person gets into a fighting position") generated by four configurations from the same noise (Fig. 4(a) of the paper).

### Figures of the paper

Every figure of the paper and its supplement is in `assets/figures/` as PDF (vector) and PNG; the architecture diagram is also there as SVG and as its draw.io source (`pipeline.drawio`).

| File | Figure |
|---|---|
| `pipeline` | Fig. 1: overview of the 10-step sampler and where precision is reduced |
| `bitwidth` | Fig. 2: FID and physics against weight bit-width |
| `fid_vs_penetration` | Fig. 3: penetration against FID for published generators and quantized Light-T2M |
| `qual_fighting` | Fig. 4(a): one test caption generated by four configurations (PNG) |
| `spectrum` | Fig. 4(b): spectrum of the joint motion against FP32 under 8-bit activations, the gate and FP16 |
| `device` | Fig. S1: time and energy per motion on the Jetson Orin Nano |
| `cpu_edge` | Fig. S2: time per motion of the sampler on CPUs with ONNX Runtime |

<p align="center">
  <img src="assets/figures/fid_vs_penetration.png" width="560" alt="Penetration against FID">
</p>

## Citation

If you find this work useful, please cite:

```bibtex
@article{gaur2026whatfid,
  title   = {What {FID} Misses: Physical Plausibility of Quantized Text-to-Motion Generation on Edge Devices},
  author  = {Gaur, Krish and Ruan, Shanq-Jang},
  journal = {IEEE Internet of Things Journal},
  note    = {Under review},
  year    = {2026}
}
```

> K. Gaur and S.-J. Ruan, "What FID misses: Physical plausibility of quantized text-to-motion generation on edge devices," *IEEE Internet of Things Journal*, under review, 2026.

This work quantizes Light-T2M. Please also cite it:

```bibtex
@inproceedings{zeng2025lightt2m,
  author    = {Zeng, Ling-An and Huang, Guohong and Wu, Gaojie and Zheng, Wei-Shi},
  title     = {{Light-T2M}: A Lightweight and Fast Model for Text-to-Motion Generation},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {39},
  number    = {9},
  pages     = {9797--9805},
  year      = {2025},
  doi       = {10.1609/aaai.v39i9.33062}
}
```

## Acknowledgements

This work was supported by EverBot Technology under Grant NTUST-EB-No. 12731. Computation used the resources of the National Center for High-Performance Computing (NCHC), National Institutes of Applied Research (NIAR), Taiwan. We thank the authors of [Light-T2M](https://github.com/qinghuannn/light-t2m), [MoGenTS](https://github.com/weihaosky/mogents), [HumanML3D](https://github.com/EricGuo5513/HumanML3D) and [MARDM](https://github.com/neu-vi/MARDM) for releasing their code and models; `haarq/biomech.py` re-implements the physical metrics of BioVAE for comparison with its published numbers.

## License

This project is released under the [MIT License](LICENSE). Light-T2M, MoGenTS, HumanML3D and KIT-ML are not included and keep their own licenses.
