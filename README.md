# Panorama Image Stitching on the GPU – Final Project

CSC14120 – Parallel Programming · **Group 09**

| Student ID | Full name |
|---|---|
| 23127004 | Lê Nhật Khôi |
| 23127157 | Nguyễn Hoàng Gia Bảo |
| 23127165 | Nguyễn Hải Đăng |

**Presentation video (YouTube, unlisted):** https://youtu.be/-wToOk5sSUw

Two overlapping photos taken by **rotating** the camera are stitched into one panorama with a 6-stage pipeline: grayscale + Gaussian blur → FAST keypoints → ORB-style descriptors → Hamming matching with the ratio test → RANSAC homography → inverse warping with feathering. One program contains every version: **V0** (sequential C++), **V1** (basic CUDA, every stage on the GPU) and the optimized versions **V2, V3, …**, each adding one optimization to the previous one. Every CUDA version produces **exactly the same result as V0, bit for bit** (checked with `--verify`).

The full report (methods, profiling, every version, results, gallery) is the notebook **`Group09_Final.ipynb`**.

## Contents

```
Group09_Final/
├── Group09_Final.ipynb        report (Colab notebook, all outputs saved)
├── Group09_Final.pdf          the notebook exported to PDF
├── README.md                  this file
└── src/
    ├── common.h               data types and ALL parameters (same for every version)
    ├── versions.h             common interface of the versions
    ├── main.cu                command line, timing (warm-up + N runs), --verify, --profile, JSON output
    ├── cuda_utils.cuh         CHECK macro, GPU name
    ├── v0_orb.cpp             V0: the sequential pipeline (one function per stage)
    ├── gpu_pipeline.cu        V1, V2, ...: the CUDA pipeline, version -> optimizations (OPT_ORDER)
    ├── gpu_common.cuh         exact arithmetic helpers, device buffers, CUDA-event timing, profiler
    ├── gpu_preprocess.cuh     stage 1 kernels (gray, separable blur; shared-memory variant)
    ├── gpu_detect.cuh         stage 2 kernels (FAST, NMS, deterministic top-K; scan variant)
    ├── gpu_describe_match.cuh stage 3 and 4 kernels (rotated BRIEF; matching, warp variant)
    ├── gpu_homography.cuh     stage 5 kernels (RANSAC, refinement; warp variant)
    ├── gpu_warp.cuh           stage 6 kernels (warp + blend; vectorized variant)
    ├── stb_impl.cpp           compiles the stb image libraries
    ├── stb_image.h            image loading  (stb, Sean Barrett, public domain)
    ├── stb_image_write.h      image saving   (stb, Sean Barrett, public domain)
    └── tools/
        ├── prepare_dataset.py raw photos -> 16:9 crop -> small / medium / large
        └── make_synthetic.py  synthetic pair + ground-truth homography
```

**Dataset** (raw photos + prepared `dataset/` folder): https://drive.google.com/drive/folders/1m3B6xGSswuoUuVjhIwA0drnL2oA6g9Sz?usp=drive_link

## Requirements

| | Used for the report |
|---|---|
| GPU | NVIDIA **Tesla T4** (Google Colab, 15 GB, compute capability 7.5); any GPU with compute capability ≥ 6.0 works |
| CUDA toolkit | nvcc 13.0 on Colab (CUDA 12.x also works) |
| C++ compiler | the host compiler used by nvcc, C++17 |
| Memory | about 1 GB of GPU memory for the large (3840×2160) pairs |
| Python (dataset tools, notebook) | Python 3 with Pillow, NumPy, pandas, matplotlib; `pillow-heif` only for iPhone HEIC photos |
| Profiling (optional) | Nsight Systems (`nsys`) and Nsight Compute (`ncu`) if present in the CUDA installation |

## Running the report on Colab (recommended)

1. Put the folder `Group09_Final/` with `src/` and `raw_photos/` in **My Drive** (or upload `src/` and `raw_photos/` to `/content/work`).
2. Open `Group09_Final.ipynb` in Colab, choose *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all* (about 15–30 minutes). The notebook builds the program from `src/`, prepares the dataset, runs every version on every pair and size, verifies them against V0, profiles them and draws the tables, charts and panoramas.

`raw_photos/` contains one sub-folder per pair with exactly 2 photos (left photo first in alphabetical order, or named `left.*` / `right.*`); folders whose name starts with `challenging` are the challenging pairs.

## Building and running by hand

```bash
# Build (one program for all versions)
nvcc -O2 -std=c++17 -arch=native src/main.cu src/v0_orb.cpp src/gpu_pipeline.cu src/stb_impl.cpp -o stitch

# List the versions
./stitch --versions

# Prepare the dataset: 16:9 crop, 3 sizes (small 1280x720, medium 1920x1080, large 3840x2160)
python3 src/tools/prepare_dataset.py raw_photos dataset
# Synthetic pair with a known homography (camera rotated by 20 degrees)
python3 src/tools/make_synthetic.py raw_photos/site1_san_truong/left.jpg dataset/synthetic 20

# Stitch one pair with the sequential version and with a CUDA version
./stitch dataset/site1_san_truong/medium/A.jpg dataset/site1_san_truong/medium/B.jpg pano.jpg --version 0 --runs 5
./stitch dataset/site1_san_truong/medium/A.jpg dataset/site1_san_truong/medium/B.jpg pano.jpg --version 3 --runs 10 --verify --profile

# Correctness on the synthetic pair (homography error against the ground truth)
./stitch dataset/synthetic/medium/A.jpg dataset/synthetic/medium/B.jpg syn.jpg --version 1 --gt dataset/synthetic/medium/H_gt.txt
```

Command line:

```
./stitch <left_image> <right_image> <output_image> [--version N] [--runs N] [--gt H_gt.txt]
         [--json result.json] [--dump matches.txt] [--verify] [--profile] [--opts LIST]
./stitch --versions
```

| Option | Meaning |
|---|---|
| `--version N` | 0 = sequential V0 (default); 1 = basic CUDA; 2, 3, … = optimized CUDA versions |
| `--runs N` | number of timed runs (default 5), after 1 untimed warm-up run; average and minimum are reported |
| `--gt FILE` | ground-truth homography B → A (9 numbers): prints the corner error in pixels |
| `--verify` | also runs V0 on the same input and compares keypoints, descriptors, matches, inliers, H and panorama |
| `--profile` | one extra untimed run with CUDA events around every kernel: per-kernel times |
| `--json FILE` | writes all results (per-stage times, transfers, statistics, H, verification, kernel profile, timeline) as JSON |
| `--dump FILE` | writes keypoints and matches (with inlier flags) for the figures |
| `--opts LIST` | exploration only: V1 + the listed optimizations (`pinned,streams,refine,ransacwarp,ransachybrid,detectscan,matchwarp,warpvec,smem`) |

Input: JPG or PNG (any format read by stb_image). Output: `.jpg` or `.png` according to the extension. Exit code 0 = panorama written, 2 = stitching failed (not enough RANSAC inliers or invalid homography). Image loading and saving are excluded from all timings.

## Expected output

For each run the program prints the version, the GPU and CPU names, the time of every stage, the kernel sum, the host↔device transfers and the end-to-end time (average and minimum), the statistics and the homography, and writes the panorama. With `--verify` it ends with a report such as:

```
Verification of V3 against V0 (same input):
  keypoints A identical : 2000 / 2000
  keypoints B identical : 2000 / 2000
  descriptors identical : 4000 / 4000 (0 differing bits)
  matches identical     : ... / ...
  RANSAC inliers        : V0 ..., V3 ..., identical inlier flags ...
  homography            : max |H - H_V0| = 0, max corner distance = 0 px
  panorama              : same size, max |difference| = 0, differing values = 0.0000%
  => IDENTICAL to V0 (bit for bit)
```

The measured times, speedups and profiles are in the notebook (section 7). Times depend on the GPU and on the load of the Colab machine.

## Main parameters (`src/common.h`)

Gaussian σ = 1.5 (9 taps) · FAST threshold 20, top K = 2000 keypoints per image · rotated BRIEF 256 bits, patch radius 15 · ratio test 0.8, max Hamming distance 80 · RANSAC 2000 hypotheses (samples pre-generated with a fixed seed), threshold 3 px at 1280 px width (scaled with the width), 3 least-squares refinement iterations · feathering blend. Every version uses exactly these parameters.

## References and AI usage

Algorithms: FAST (Rosten & Drummond 2006), BRIEF (Calonder et al. 2010), ORB (Rublee et al. 2011), ratio test (Lowe 2004), RANSAC (Fischler & Bolles 1981), DLT with normalization (Hartley & Zisserman), inclusive scan (Hillis & Steele 1986). CUDA techniques from the CUDA C++ Programming Guide and Best Practices Guide. The `CHECK` macro is adapted from the course demo code; image I/O uses stb (public domain). The full reference list and the AI tool usage declaration (Claude, Anthropic) are at the end of the notebook.
