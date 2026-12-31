"""Low-readout 3-qubit Quantum Spatial Compass for live vision.

Measures only (x_MSB, y_MSB, output) from the NEQR edge detection circuit to
estimate quadrant edge density and a 2D steering vector (dx, dy) without full
classical image reconstruction.

Run the live webcam demo directly from PowerShell:
    uv run python -m qed_project.compass
    uv run python -m qed_project.compass --mode axis_separated --size 16
    uv run python -m qed_project.compass --camera 1 --dshow
"""

import argparse
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter
from qiskit import ClassicalRegister, transpile
from qiskit_aer import AerSimulator

from qed_project.colorPreProcessing import quantize_uint8
from qed_project.imageSources import ImageFrame, OpenCVCameraSource
from qed_project.pipeline import build_full_edge_detection_circuit
from qed_project.shift import build_single_axis_edge_circuit

BackendMode = Literal["unified", "axis_separated"]
Quadrant = Literal["TL", "TR", "BL", "BR"]


@dataclass(frozen=True)
class CompassConfig:
    """Configuration for the 3-qubit Quantum Spatial Compass."""

    size: tuple[int, int] = (8, 8)
    num_intensity_bits: int = 2
    threshold: int = 1
    backend_mode: BackendMode = "unified"
    shots: int = 256
    blur_radius: float = 0.8
    bg_gain: float = 1.8
    compressed: bool = True
    seed: int | None = None


@dataclass(frozen=True)
class CompassReading:
    """Quadrant edge-density readout and steering vector for one frame."""

    quadrant_counts: dict[Quadrant, int]
    quadrant_probs: dict[Quadrant, float]
    dominant_quadrant: Quadrant | None
    steering_xy: tuple[float, float]  # (dx, dy) in [-1, 1]; +x right, +y down
    edge_hit_rate: float
    measured_qubits: int
    total_shots: int
    latency_s: float
    quantized_grid: np.ndarray


def frame_to_gray_float(frame: ImageFrame) -> np.ndarray:
    """Convert an HWC or HW ImageFrame into Rec. 709 grayscale float in [0, 255]."""
    arr = np.asarray(frame.data, dtype=float)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    raise ValueError(f"Unsupported frame shape {arr.shape} for 2D compass.")


def preprocess_for_compass(
    frame: ImageFrame,
    config: CompassConfig,
    background_gray: np.ndarray | None = None,
) -> np.ndarray:
    """Downsample, optionally subtract a static background, blur, and quantize."""
    gray = frame_to_gray_float(frame)
    if background_gray is not None and background_gray.shape == gray.shape:
        gray = np.clip(np.abs(gray - background_gray) * config.bg_gain, 0.0, 255.0)

    height, width = config.size
    pil_gray = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))
    if config.blur_radius > 0:
        pil_gray = pil_gray.filter(ImageFilter.GaussianBlur(radius=config.blur_radius))
    resized = pil_gray.resize((width, height), Image.Resampling.LANCZOS)
    return quantize_uint8(np.asarray(resized, dtype=np.uint8), config.num_intensity_bits)


def _measure_compass_quadrants(
    qc,
    simulator: AerSimulator,
    shots: int,
    seed: int | None,
) -> dict[Quadrant, int]:
    """Attach a 3-qubit (x_MSB, y_MSB, output) measurement and sample counts."""
    c_reg = ClassicalRegister(3, "compass")
    qc.add_register(c_reg)
    # Bitstring order is MSB-first: "{output}{y_msb}{x_msb}"
    qc.measure(qc.qregs[0][-1], c_reg[0])  # x_MSB: 0=Left, 1=Right
    qc.measure(qc.qregs[1][-1], c_reg[1])  # y_MSB: 0=Top,  1=Bottom
    qc.measure(qc.qregs[-1][0], c_reg[2])  # output: 1=Edge

    tqc = transpile(qc, backend=simulator, optimization_level=0)
    raw_counts = simulator.run(tqc, shots=shots, seed_simulator=seed).result().get_counts()

    quad_map: dict[str, Quadrant] = {
        "00": "TL",
        "01": "TR",
        "10": "BL",
        "11": "BR",
    }
    quad_counts: dict[Quadrant, int] = {"TL": 0, "TR": 0, "BL": 0, "BR": 0}
    for bitstring, count in raw_counts.items():
        if bitstring[0] == "1":
            quad_counts[quad_map[bitstring[1:3]]] += count
    return quad_counts


def run_quantum_compass(
    frame: ImageFrame,
    config: CompassConfig = CompassConfig(),
    background_gray: np.ndarray | None = None,
    simulator: AerSimulator | None = None,
) -> CompassReading:
    """Run the 3-qubit Quantum Spatial Compass on one ImageFrame."""
    t0 = perf_counter()
    sim = simulator if simulator is not None else AerSimulator()
    q_grid = preprocess_for_compass(frame, config, background_gray=background_gray)

    quad_counts: dict[Quadrant, int] = {"TL": 0, "TR": 0, "BL": 0, "BR": 0}
    total_shots = config.shots

    # Exact flat-frame shortcut: cannot have |Delta I| > threshold
    if int(q_grid.max()) - int(q_grid.min()) > config.threshold:
        if config.backend_mode == "unified":
            qc = build_full_edge_detection_circuit(
                q_grid,
                threshold=config.threshold,
                num_intensity_bits=config.num_intensity_bits,
                measure=False,
                compressed=config.compressed,
            )
            quad_counts = _measure_compass_quadrants(
                qc, sim, shots=config.shots, seed=config.seed
            )
        elif config.backend_mode == "axis_separated":
            per_axis_shots = max(1, config.shots // 2)
            total_shots = 2 * per_axis_shots
            for offset, direction in enumerate(("x", "y")):
                qc = build_single_axis_edge_circuit(
                    q_grid,
                    threshold=config.threshold,
                    direction=direction,
                    num_intensity_bits=config.num_intensity_bits,
                    reencode_intensity=False,
                    compressed=config.compressed,
                )
                axis_seed = None if config.seed is None else config.seed + offset
                axis_counts = _measure_compass_quadrants(
                    qc, sim, shots=per_axis_shots, seed=axis_seed
                )
                for q_name in quad_counts:
                    quad_counts[q_name] += axis_counts[q_name]
        else:
            raise ValueError(f"Unknown backend_mode: {config.backend_mode!r}")

    total_edges = sum(quad_counts.values())
    if total_edges > 0:
        quad_probs = {k: v / total_edges for k, v in quad_counts.items()}
        dominant: Quadrant | None = max(quad_counts, key=lambda k: quad_counts[k])
        right = quad_counts["TR"] + quad_counts["BR"]
        left = quad_counts["TL"] + quad_counts["BL"]
        bottom = quad_counts["BL"] + quad_counts["BR"]
        top = quad_counts["TL"] + quad_counts["TR"]
        dx = (right - left) / total_edges
        dy = (bottom - top) / total_edges
    else:
        quad_probs = {"TL": 0.0, "TR": 0.0, "BL": 0.0, "BR": 0.0}
        dominant = None
        dx, dy = 0.0, 0.0

    return CompassReading(
        quadrant_counts=quad_counts,
        quadrant_probs=quad_probs,
        dominant_quadrant=dominant,
        steering_xy=(dx, dy),
        edge_hit_rate=total_edges / max(1, total_shots),
        measured_qubits=3,
        total_shots=total_shots,
        latency_s=perf_counter() - t0,
        quantized_grid=q_grid,
    )


def run_live_webcam_demo(
    device_index: int = 0,
    config: CompassConfig = CompassConfig(),
    use_dshow: bool = False,
) -> None:
    """Launch an interactive OpenCV window running the 3-qubit Quantum Compass."""
    import cv2

    sim = AerSimulator()
    background_gray: np.ndarray | None = None

    print(
        f"Starting Quantum Spatial Compass ({config.backend_mode}, "
        f"{config.size[0]}x{config.size[1]}, q={config.num_intensity_bits}, "
        f"{config.shots} shots)..."
    )
    print("Controls: [b] capture background  |  [c] clear background  |  [q] quit")

    with OpenCVCameraSource(device_index=device_index, use_dshow=use_dshow) as cam:
        for frame in cam.frames():
            reading = run_quantum_compass(
                frame,
                config=config,
                background_gray=background_gray,
                simulator=sim,
            )

            canvas = cv2.cvtColor(frame.data, cv2.COLOR_RGB2BGR)
            h, w = canvas.shape[:2]
            cx, cy = w // 2, h // 2

            quad_boxes: dict[Quadrant, tuple[int, int, int, int]] = {
                "TL": (0, 0, cx, cy),
                "TR": (cx, 0, w, cy),
                "BL": (0, cy, cx, h),
                "BR": (cx, cy, w, h),
            }
            if reading.dominant_quadrant is not None:
                x0, y0, x1, y1 = quad_boxes[reading.dominant_quadrant]
                overlay = canvas.copy()
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 180, 255), -1)
                cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)

            cv2.line(canvas, (cx, 0), (cx, h), (220, 220, 220), 1)
            cv2.line(canvas, (0, cy), (w, cy), (220, 220, 220), 1)
            for q_name, (x0, y0, _, _) in quad_boxes.items():
                pct = 100.0 * reading.quadrant_probs[q_name]
                color = (0, 230, 255) if q_name == reading.dominant_quadrant else (230, 230, 230)
                cv2.putText(
                    canvas,
                    f"{q_name}: {pct:4.1f}%",
                    (x0 + 12, y0 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                )

            dx, dy = reading.steering_xy
            tip = (int(cx + dx * w * 0.32), int(cy + dy * h * 0.32))
            cv2.arrowedLine(canvas, (cx, cy), tip, (0, 255, 120), 4, tipLength=0.25)

            # Picture-in-picture preview of the exact quantized NEQR grid
            max_lvl = (1 << config.num_intensity_bits) - 1
            pip_gray = (reading.quantized_grid * (255 // max_lvl)).astype(np.uint8)
            pip = cv2.resize(pip_gray, (112, 112), interpolation=cv2.INTER_NEAREST)
            pip_bgr = cv2.cvtColor(pip, cv2.COLOR_GRAY2BGR)
            canvas[h - 124 : h - 12, w - 124 : w - 12] = pip_bgr
            cv2.rectangle(canvas, (w - 124, h - 124), (w - 12, h - 12), (255, 255, 255), 1)

            fps = 1.0 / max(1e-6, reading.latency_s)
            bg_tag = "BG-SUB ON" if background_gray is not None else "RAW"
            status = (
                f"3-Qubit Compass ({config.shots} shots) | {fps:.1f} FPS "
                f"({reading.latency_s * 1000:.0f} ms) | {bg_tag} | "
                f"Target: {reading.dominant_quadrant or 'NONE'}"
            )
            cv2.rectangle(canvas, (0, h - 32), (w - 134, h), (20, 20, 20), -1)
            cv2.putText(
                canvas,
                status,
                (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
            )

            cv2.imshow("Quantum Spatial Compass (NEQR)", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                background_gray = frame_to_gray_float(frame)
                print("Captured static background frame.")
            if key == ord("c"):
                background_gray = None
                print("Cleared background frame.")

    cv2.destroyAllWindows()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live 3-Qubit Quantum Spatial Compass")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument(
        "--mode",
        choices=("unified", "axis_separated"),
        default="unified",
        help="Quantum circuit backend mode",
    )
    parser.add_argument("--size", type=int, default=8, help="Power-of-2 grid size (8 or 16)")
    parser.add_argument("--shots", type=int, default=256, help="Measurement shots per frame")
    parser.add_argument(
        "--dshow",
        action="store_true",
        help="Use Windows DirectShow (CAP_DSHOW) if default MSMF opens slowly",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cfg = CompassConfig(
        size=(args.size, args.size),
        backend_mode=args.mode,
        shots=args.shots,
    )
    run_live_webcam_demo(device_index=args.camera, config=cfg, use_dshow=args.dshow)