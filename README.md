# Quantum Edge Detection (2D & 3D Volumetric NEQR)

A modular Qiskit framework for **2D color and 3D volumetric quantum edge detection** using **Novel Enhanced Quantum Representation (NEQR)**, **$N$-dimensional ESOP Boolean circuit compression**, and **overlap-tiled execution** across real-world biomedical, autonomous driving, and astronomical datasets.

The core 2D pipeline reproduces and benchmarks the fully quantum NEQR edge-detection architecture of **Sun (2026)** (*A Fully Quantum Algorithm for Image Edge Detection*, [arXiv:2604.23535](https://arxiv.org/abs/2604.23535)), then extends it with $N$-dimensional ESOP Boolean compression, seam-free overlapping tiling, and a 3D volumetric formulation with zero multi-axis edge bleed.

Rather than treating quantum edge detection as a black-box demo, this repository instruments every submodule at the decomposed native-gate level (`u`, `cx`), quantifies the classical-to-quantum state-preparation bottleneck, and introduces architectural optimizations that cut entangling gate counts by **14×–103×** while preserving **100% exact (`F1 = 1.000`)** agreement with classical finite-difference references.

---

## Key Engineering Highlights

* **$N$-Dimensional ESOP-Compressed NEQR (`neqr.py`):** Replaces naive pixel-by-pixel multi-controlled `X` (`MCX`) encoding with recursive Shannon / Positive-Davio / Negative-Davio XOR synthesis, distance-1 cube merging, cross-bit sharing, and incremental polarity tracking—reducing `CX` counts by **5.8×–103.3×** in 2D and **14.1×–16.2×** in 3D with zero loss of exactness ($U^\dagger = U$).
* **3D Volumetric Extension with Zero Multi-Axis Bleed (`pipeline3d.py`):** Extends gradient-based NEQR edge detection to 3D voxel volumes (`|x⟩|y⟩|z⟩`) using:
  * **Clean $2q$ register reuse & carry-ancilla sharing:** Drops single-axis width to $n_x + n_y + n_z + 2q + 3$ qubits (16 qubits for `8×8×8, q=2`; 20 qubits for `8×8×8, q=4`; 25 qubits for full native 8-bit `4×4×4, q=8`).
  * **Threshold-gated direction-aware shifting:** Gates the coordinate shift on `sign AND (|ΔI| > T)`, eliminating multi-axis edge bleed completely—verified to `F1 = 1.000` even on pure 3D random noise.
* **Seam-Free Overlapping Quantum Tiling (`colorPreProcessing.py`, `volumePreProcessing.py`):** Slides overlapping power-of-two quantum tiles across arbitrary-resolution 2D images and 3D volumes, stripping cyclic NEQR wrap-around artifacts on all tile boundaries and skipping mathematically flat tiles/axes.
* **Pluggable `ImageSource` Abstraction (`imageSources.py`):** Unified `ImageFrame` (`HW`, `HWC`, `DHW`) interface supporting in-memory NumPy arrays, HuggingFace datasets (`BDD100K`, `Waymo`, `Galaxy10 DECaLS`), **MedMNIST3D** 3D CT/MRA scans, and the **NASA Image Library API** (JWST / Hubble).
* **Rigorous Benchmarking (`benchmark.py`):** Hardware-agnostic `u`/`cx` gate decomposition, 2-qubit circuit depth tracking, Qiskit Aer vs. classical NumPy/SciPy Sobel timing, and Precision/Recall/F1/IoU evaluation.

---

## Visual Results

> *Drop your saved notebook figures into `assets/` with the filenames below to render the full gallery directly on GitHub.*

### 3D Biomedical Volumes (MedMNIST3D, `q=4`, 20 Qubits/Pass)
![3D Brain Vessel Surface Extraction](assets/vesselmnist3d_q4.png)
![3D Abdominal CT Organ Edges](assets/organmnist3d_28x28x28.png)

### Autonomous Driving & Deep-Space Astronomy (`q=4`, 19 Qubits/Pass)
![BDD100K and Waymo Street Scenes](assets/driving_bdd100k_waymo.jpg)
![Galaxy10 DECaLS and NASA JWST Nebula](assets/astronomy_galaxy10_jwst.jpg)

---

## Empirical Benchmarks

### 1. The State-Preparation Bottleneck (`8×8, q=2` Unified 2D Pipeline)

Decomposing the full 20-qubit unified 2D pipeline into `["u", "cx"]` (`optimization_level=0`) reveals that the $O(n + q)$ edge-detection core requires only **142 `CX` gates (~0.8%)**, while naive NEQR and controlled-NEQR state preparation consume **~99.2%** of all entangling gates. ESOP compression collapses that overhead by **20.8×** on the full circuit (`40.1×` on the standalone NEQR oracle):

| Module | Qubits | Naive `CX` | ESOP-Compressed `CX` | Reduction |
|---|---:|---:|---:|---:|
| `NEQR oracle (1x)` | 8 | 5,214 | 130 | **40.1×** |
| `AbsDiff (Cuccaro)` | 6 | 42 | 42 | 1.0× |
| `Shift (core, no c-NEQR)` | 10 | 21 | 21 | 1.0× |
| `Shift (with c-NEQR†/NEQR)` | 10 | 12,797 | 393 | **32.6×** |
| `Threshold (FTPO + QPA, T=1)` | 5 | 8 | 8 | 1.0× |
| **Full 2D Pipeline (Steps 1–7)** | **20** | **18,804** | **904** | **20.8×** |

### 2. Naive vs. ESOP-Compressed Scaling (2D & 3D)

| Configuration | Qubits | Naive `CX` | Comp `CX` | `CX` Reduction | Ref F1 |
|---|---:|---:|---:|---:|---:|
| `4×4, q=2` (2D Unified) | 18 | 3,012 | 520 | **5.8×** | `1.000` |
| `8×8, q=2` (2D Unified) | 20 | 18,804 | 904 | **20.8×** | `1.000` |
| `8×8, q=3` (2D 1-axis) | 19 | 13,271 | 671 | **19.8×** | `1.000` |
| `16×16, q=2` (2D 1-axis) | 18 | 48,639 | 471 | **103.3×** | `1.000` |
| `4×4×4 Cube, q=2` (3D Unified) | 21 | 39,989 | 2,845 | **14.1×** | `1.000` |
| `8×8×8 Sphere, q=2` (3D 1-axis) | 17* | 81,493 | 5,029 | **16.2×** | `1.000` |

*\*Reduced to 16 qubits after merging the uncomputed `AbsDiff` carry qubit with the Step 4 shift ancilla.*

![Naive vs ESOP-Compressed CX Scaling](assets/esop_cx_reduction.png)

### 3. Many-Bit 3D Scaling (`4×4×4` Real Abdominal CT Crop, `q = 4 → 8`)

Increasing bit depth from 4-bit (16 levels) to native 8-bit grayscale (256 levels)—a **16× expansion in intensity states**—grows entangling gates by only **2.18×** (~435–474 `CX` per bit-plane), verifying linear $O(q)$ circuit scaling even on noisy medical CT tissue:

| Bit Depth (`q`) | Intensity Levels | Qubits (1-axis) | Compressed `CX` (1-axis) | Aer Sim (3 axes) | Ref F1 |
|---|---:|---:|---:|---:|---:|
| `q = 4` | 16 | 17 | 1,741 | `0.33s` | `1.000` |
| `q = 5` | 32 | 19 | 2,338 | `0.45s` | `1.000` |
| `q = 6` | 64 | 21 | 2,805 | `1.07s` | `1.000` |
| `q = 8` | 256 | 25 | 3,795 | `15.84s` | `1.000` |

### 4. Multi-Domain Real-World Runs (Seamless Overlapping Tiling, `q = 4`)

| Domain & Dataset | Grid / Volume | Qubits/Pass | Mode / Threshold | Runtime | Ref F1 | vs. Sobel F1 |
|---|---|---:|---|---:|---:|---:|
| **Medical 3D (VesselMNIST3D)** | `18×18×18` (5,832 voxels) | 20 | 3D Tiled, `T=3` | `11.5s` | `1.0000` | `0.761` |
| **Medical 3D (OrganMNIST3D)** | `28×28×28` (21,952 voxels) | 20 | 3D Tiled, `T=3` | `150.0s` | `1.0000` | `0.611` |
| **Driving (BDD100K Night)** | `42×70` (1280×720 src) | 19 | Luminance, `T=2` | `39.4s` | `1.0000` | `0.661` |
| **Driving (Waymo Daytime)** | `42×70` (1920×1280 src) | 19 | Luminance, `T=2` | `107.2s` | `1.0000` | `0.578` |
| **Astronomy (Galaxy10 DECaLS)** | `56×56` (256×256 src) | 19 | Luminance, `T=1` | `6.1s` | `1.0000` | `0.515` |
| **Astronomy (NASA JWST Carina)** | `56×56` (NIRCam) | 19 | `rgb_or`, `T=2` | `26.2s` | `1.0000` | `0.536` |

*(Lower F1 against raw un-thinned Sobel reflects a qualitative difference: 3×3 / 3×3×3 Sobel fires on both sides of gradients and blurs dense regions into thick 2–3 pixel bands, whereas direction-aware NEQR pins every boundary to a single 1-pixel/1-voxel darker contour.)*

---

## Engineering Takeaways: Hardware Limits & Where Quantum Fits

* **Circuit cost scales with scene entropy, not just pixel count:** On identical `42×70, q=4` grids, daytime Waymo traffic (`107.2s`) took **2.7× longer** than night BDD100K highway scenes (`39.4s`) and **17.5× longer** than `56×56` Galaxy10 deep-sky imagery (`6.1s`). Sparse, high-contrast modalities (astronomy, 3D angiography, depth-gated scans) compress aggressively under ESOP and benefit heavily from flat-tile skipping; dense daytime RGB textures approach worst-case bit-plane entropy.
* **Why drop-in quantum filters don't beat GPUs today:** Classical NumPy Sobel processes `16×16` in `~0.034 ms`. Even on future fault-tolerant hardware, loading live classical camera pixels via per-frame ESOP encoding and measuring thousands of shots to reconstruct a classical image erases the $O(n + q)$ processing speedup.
* **Path to genuine quantum advantage:** Real utility requires removing *both* classical I/O walls—feeding **quantum-native sensors** (e.g., quantum LiDAR/imaging) or offline 3D volumetric datasets directly into quantum memory, and consuming the unmeasured edge superposition via **low-readout spatial summaries** or **downstream Quantum Machine Learning (QML)** classifiers.

---

## Repository Architecture

```text
qed-project/
├── src/qed_project/
│   ├── arithmetic.py          # Reversible Cuccaro adder/subtractor, AbsDiff, inc/dec
│   ├── neqr.py                # 2D & N-D NEQR encoding + exact ESOP Boolean minimizer
│   ├── shift.py               # Direction-aware shifting, c-NEQR, lean 2D single-axis circuit
│   ├── threshold.py           # FTPO + QPA quantum intensity thresholding
│   ├── pipeline.py            # Unified & axis-separated 2D edge detection + reference
│   ├── pipeline3d.py          # 3D voxel NEQR, 2q clean uncomputation & threshold-gated shift
│   ├── imageSources.py        # ImageFrame + Array, HuggingFace, MedMNIST3D & NASA adapters
│   ├── colorPreProcessing.py  # 2D preprocessing, luminance/RGB-OR, overlapping quantum tiling
│   ├── volumePreProcessing.py # 3D preprocessing, overlapping voxel tiling, 3D Sobel baseline
│   └── benchmark.py           # Gate/depth decomposition, Aer vs. classical timing, F1/IoU
├── notebooks/                 # Interactive verification, visualization & benchmark notebooks
├── assets/                    # Saved plots & side-by-side comparisons
└── pyproject.toml
```

---

## Quickstart

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone [https://github.com/spenh48/qed-project.git](https://github.com/spenh48/qed-project.git)
cd qed-project
uv sync
```

### Run Tiled 2D Astronomy Edge Detection (NASA JWST)

```python
from qed_project.colorPreProcessing import ColorEdgeConfig, run_color_edge_detection
from qed_project.imageSources import NASAImageSource

cfg = ColorEdgeConfig(
    size=(56, 56),
    tile_size=16,
    num_intensity_bits=4,
    threshold=2,
    color_mode="rgb_or",
    backend_mode="axis_separated",
    shots=16384,
)

with NASAImageSource(query="James Webb Carina Nebula", limit=1) as src:
    result = run_color_edge_detection(src.first(), cfg)

assert (result.combined_edges == result.reference_edges).all()
```

### Run Tiled 3D Volumetric Edge Detection (MedMNIST3D)

```python
from qed_project.imageSources import MedMNIST3DSource
from qed_project.volumePreProcessing import VolumeEdgeConfig, run_volume_edge_detection

cfg = VolumeEdgeConfig(
    size=(18, 18, 18),
    tile_size=8,
    num_intensity_bits=4,
    threshold=3,
    shots=16384,
    smooth_sigma=0.4,
)

with MedMNIST3DSource(dataset="vesselmnist3d", split="test", size=28, limit=1) as src:
    res = run_volume_edge_detection(src.first(), cfg)

assert (res.edges == res.reference_edges).all()
```

---

## Roadmap

- [x] Core reversible arithmetic, NEQR, direction-aware shifting, and FTPO/QPA thresholding
- [x] Pluggable `ImageSource` architecture (`Array`, `HuggingFace`, `MedMNIST3D`, `NASA`)
- [x] Empirical gate/depth/runtime benchmarking against classical Sobel baselines
- [x] $N$-dimensional ESOP-compressed NEQR (`14×–103×` `CX` reduction)
- [x] 3D voxel quantum edge detection (`pipeline3d.py`) with zero multi-axis bleed & high-bit (`q = 4 → 8`) validation
- [ ] **Milestone 10 — Live Vision & 3-Qubit Quantum Spatial Compass:** Stream live webcam frames via `OpenCVCameraSource` and measure only `(x_MSB, y_MSB, output)` for low-shot quadrant tracking without full image readout
- [ ] **Expanded Astronomy Suite:** Multi-target JWST/Hubble comparisons and 3D astronomical spectral data cubes (FITS)
- [ ] **Downstream QML Head:** Pass unmeasured quantum edge states directly into a variational quantum classifier

---

## References

1. **Primary Base Algorithm:** F. Sun, *"A Fully Quantum Algorithm for Image Edge Detection,"* arXiv:2604.23535 [quant-ph], Apr. 2026. [https://doi.org/10.48550/arXiv.2604.23535](https://doi.org/10.48550/arXiv.2604.23535)
2. **NEQR Image Encoding:** Y. Zhang, K. Lu, Y. Gao, and M. Wang, *"NEQR: a novel enhanced quantum representation of digital images,"* *Quantum Information Processing*, vol. 12, no. 8, pp. 2833–2860, 2013.
3. **Quantum Ripple-Carry Arithmetic:** S. A. Cuccaro, T. G. Draper, S. A. Kutin, and D. P. Moulton, *"A new quantum ripple-carry addition circuit,"* arXiv:quant-ph/0410184, 2004. [https://arxiv.org/abs/quant-ph/0410184](https://arxiv.org/abs/quant-ph/0410184)
4. **N-Dimensional Quantum Image Compression:** M. G. Amankwah, D. Camps, E. W. Bethel, R. Van Beeumen, and T. Perciano, *"Quantum pixel representations and compression for N-dimensional images,"* *Scientific Reports*, vol. 12, 7712, 2022. [https://doi.org/10.1038/s41598-022-11024-y](https://doi.org/10.1038/s41598-022-11024-y)
5. **3D Biomedical Datasets (MedMNIST3D):** J. Yang, R. Shi, D. Wei, Z. Liu, L. Zhao, B. Ke, H. Pfister, and B. Ni, *"MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification,"* *Scientific Data*, vol. 10, 41, 2023. [https://doi.org/10.1038/s41597-022-01721-8](https://doi.org/10.1038/s41597-022-01721-8)