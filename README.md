# Pose Animation

**From 2D and 3D Human Pose to Skeletal Character Animation**  
*Confidence Refinement and Contact-Constrained Skeletal Motion*

[Email](mailto:xiezecai03@qq.com) · [Paper](output/pose_animation_paper.pdf) · [Experiment index](EXPERIMENTS.md) · [Project repository](https://github.com/xiezecai/pose-animation)

A single-author course research project on video-driven skeletal animation. The system converts pretrained 2D landmarks and monocular 3D poses into a fifteen-joint character, combining confidence-gated trajectory refinement (CGTR), joint limits, root integration, and contact-conditioned leg correction. No pose network is trained.

![Figure 1: three tennis-serve frames and reconstructed skeletons on the left; a walking input frame, fixed-root and contact-corrected poses, and shared foot-displacement curves on the right](docs/assets/overview.png)

**Figure 1. From video poses to stable skeletal animation.** **(a)** Three frames (11, 30, and 49) from Penn Action tennis serve 2143, with estimated 2D landmarks above the corresponding CGTR-driven 3D skeletons. **(b)** A separate TS1 walking segment: original frame 960 appears beside fixed-root and contact-corrected reconstructions of the same refined pose. The solid skeletons match the input frame; faded skeletons show earlier poses in the detected stance interval. Below, the dashed red and solid teal curves share one axis and compare foot displacement from contact onset.

## Method

1. Estimate image landmarks and root-relative 3D joints from each video frame.
2. Refine trajectories with visibility weighting, causal confidence stabilization, and two frames of look-ahead.
3. Map joint directions to a skeletal hierarchy with constant segment lengths and flexion limits.
4. Estimate stance, integrate root translation, and correct each leg toward its foot anchor.
5. Export the animation to Blender and evaluate localization, continuity, geometry, contact slip, and display latency.

## Results

| Evaluation | Measured result |
|---|---|
| 2D localization, 64 held-out clips | NME: raw **4.464%**, CGTR **4.295%** |
| Target continuity | Angular second-difference RMS decreases **68.2%** from raw; versus Box (5), the continuity interval excludes zero but the NME interval crosses zero |
| 3D reference, MPI-INF-3DHP | CGTR MPJPE **119.79–202.12 mm** across four test subjects; TS6 MPJVE **17.22 mm/frame** |
| Subject proportions | Fixed design lengths outperform direct monocular calibration against annotated limb lengths |
| Additional contact confirmation | With Box (5) poses on 14 eligible clips out of 16, thresholded slip falls **40.56% → 0%** under a shared hysteretic mask; under the original mask, **51.04% → 12.51%** |
| Software display latency | Median **88.0 ms**, P95 **90.0 ms**, including two-frame buffering for CGTR and OpenGL skeleton rendering with llvmpipe |

![Figure 3. Paired bootstrap intervals and clip-level effects by action](docs/assets/effects.png)

**Figure 3. CGTR versus matched-look-ahead filters.** The top row shows the mean difference and 95% paired bootstrap interval. The bottom row compares each clip with Box (5). Negative values favor CGTR. Angular variation falls in **53/64** clips (82.8%), NME falls in **30/64** (46.9%), and **22/64** improve on both. For squats these counts diverge most sharply, with 15 of 16 improving in continuity and 3 of 16 in localization. [Per-clip differences](experiments/refinement/results/final/paired_clips.csv)

The [paper](output/pose_animation_paper.pdf) contains eight main pages, twenty references, and an appendix covering joint mapping, temporal controls, corruption trials, and streaming equivalence. The [experiment index](EXPERIMENTS.md) maps every figure, table, and experimental group to code and result files.

## Repository layout

```text
paper/                       LaTeX source, bibliography, and nine final figures
output/                      Final paper and qualitative-sample record
src/                         Shared pose, skeleton, inference, and metric code
experiments/
  pilot/results/             Initial causal-filter experiment
  baselines/                 Matched-delay baselines and 96-clip evaluation
  refinement/                CGTR, 3D truth, geometry, fidelity, and latency
    confirmation/            Additional frozen 16-clip confirmation
    output/                  Blender character, motion arrays, and walking GIF
scripts/
  build_paper.py             Build the final manuscript
  figures/                   Generate publication figures and Blender renders
docs/assets/                 README illustrations
EXPERIMENTS.md               Experiment-to-file mapping
requirements-lock.txt        Recorded Python environment
MANIFEST.sha256              Checksums of release files
```

## Build the paper

The build uses Python 3, pdfLaTeX, BibTeX, and CJKutf8 with the gbsn font for the Chinese first-page header. The figures are included. No dataset is required.

```bash
python scripts/build_paper.py
```

The output is `output/pose_animation_paper.pdf`.

## Run numerical checks

Install the recorded Python dependencies in an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python experiments/refinement/src/verify_modules.py
```

With the corresponding inference caches present, the independent audits verify the stored results:

```bash
python experiments/baselines/src/audit_final.py
python experiments/refinement/src/audit_results.py
```

CSV/JSON results, split definitions, frozen parameters, code, paper, figures, and the Blender example are included. Raw videos, model weights, and caches containing dataset annotations are excluded by `.gitignore`. Download and inference scripts are provided under `src/` and `experiments/*/src/`; the required cache paths are listed in [EXPERIMENTS.md](EXPERIMENTS.md). Regenerating video-frame figures requires the original frames. Blender rendering and display-latency measurements require their respective external tools and display environment.

## Figures and animation

- `scripts/figures/contact_comparison.py`: combined video-to-skeleton and contact-correction overview.
- `scripts/figures/method.py`: CGTR weights, support gate, and target hierarchy (Figure 2).
- `scripts/figures/quantitative.py`: paired intervals and per-clip differences, sensitivity, fast motion, and geometry (Figures 3–5 and 7).
- `scripts/figures/geometry.py`: walking reconstruction, root path, and latency (Figures 8–9).
- `scripts/figures/metric_pose.py`: 3D reference projections and joint residuals (Figure 6).
- `scripts/figures/render_walk.py`: Blender render samples.

[Walking preview](experiments/refinement/output/locomotion_preview.gif) · [Blender character](experiments/refinement/output/rigged_character.blend)

## Data and acknowledgments

- [Penn Action](https://dreamdragon.github.io/PennAction/): Zhang, Zhu, and Derpanis, ICCV 2013.
- [MPI-INF-3DHP](https://vcai.mpi-inf.mpg.de/3dhp-dataset/): Mehta et al., 3DV 2017.
- MediaPipe / BlazePose: pretrained pose estimation.
- [CVPR author kit](https://github.com/cvpr-org/author-kit): manuscript formatting; original template notices are retained.

Data, pretrained models, and third-party templates retain their respective terms. No additional software license is assigned in this repository.

