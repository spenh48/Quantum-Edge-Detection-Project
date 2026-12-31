"""Closed-loop active quantum vision: Foveated Zoom & Reactive Drone Arena.

Builds directly on the 3-qubit Quantum Spatial Compass (compass.py):
  1. Foveated Zoom (--demo foveated): Closed-loop virtual pan-tilt-zoom gimbal
     driven exclusively by 3-qubit (x_MSB, y_MSB, output) measurements, with
     on-demand full quantum contour inspection inside the zoomed fovea.
  2. Closed-Loop Arena (--demo arena): Top-down simulated autonomous drone
     using live 3-qubit quantum compass readouts for reactive obstacle
     avoidance or blind target pursuit.

Run from PowerShell:
    uv run python -m qed_project.active_vision --demo foveated
    uv run python -m qed_project.active_vision --demo arena
"""

import argparse
from collections import deque
from dataclasses import dataclass
import math
from time import perf_counter
from typing import Literal

import numpy as np
from qiskit import ClassicalRegister, transpile
from qiskit_aer import AerSimulator

from qed_project.compass import (
    CompassConfig,
    CompassReading,
    Quadrant,
    frame_to_gray_float,
    run_quantum_compass,
)
from qed_project.imageSources import ImageFrame, OpenCVCameraSource
from qed_project.shift import build_single_axis_edge_circuit

ArenaMode = Literal["avoid", "pursuit"]


# ============================================================================
# Shared Quantum Helper: On-Demand Foveated Contour Readout
# ============================================================================

def reconstruct_fovea_edges(
    q_grid: np.ndarray,
    threshold: int,
    num_intensity_bits: int,
    simulator: AerSimulator,
    shots: int = 1024,
    compressed: bool = True,
) -> np.ndarray:
    """Read out the 1-pixel quantum edge silhouette inside a foveated crop."""
    arr = np.asarray(q_grid, dtype=int)
    edge_map = np.zeros(arr.shape, dtype=int)
    if int(arr.max()) - int(arr.min()) <= threshold:
        return edge_map

    for direction in ("x", "y"):
        qc = build_single_axis_edge_circuit(
            arr,
            threshold=threshold,
            direction=direction,
            num_intensity_bits=num_intensity_bits,
            reencode_intensity=False,
            compressed=compressed,
        )
        nx = len(qc.qregs[0])
        ny = len(qc.qregs[1])
        c_x = ClassicalRegister(nx, "cx")
        c_y = ClassicalRegister(ny, "cy")
        c_out = ClassicalRegister(1, "cout")
        qc.add_register(c_x, c_y, c_out)

        qc.measure(qc.qregs[0], c_x)
        qc.measure(qc.qregs[1], c_y)
        qc.measure(qc.qregs[-1][0], c_out)

        tqc = transpile(qc, backend=simulator, optimization_level=0)
        counts = simulator.run(tqc, shots=shots).result().get_counts()

        for bitstring, _ in counts.items():
            out_bits, y_bits, x_bits = bitstring.split()
            if out_bits == "1":
                edge_map[int(y_bits, 2), int(x_bits, 2)] = 1

    return edge_map


# ============================================================================
# 1. Quantum Foveated Zoom Controller (Closed-Loop Virtual Gimbal)
# ============================================================================

@dataclass
class FoveatedGimbal:
    """Proportional-damped virtual pan-tilt-zoom driven by 3-qubit (dx, dy)."""

    cx: float = 0.5
    cy: float = 0.5
    zoom: float = 1.0
    max_zoom: float = 2.8
    pan_gain: float = 0.28
    zoom_in_rate: float = 0.14
    zoom_out_rate: float = 0.20
    min_hit_rate: float = 0.04

    def reset(self) -> None:
        self.cx = 0.5
        self.cy = 0.5
        self.zoom = 1.0

    def crop_box(self, height: int, width: int) -> tuple[int, int, int, int]:
        crop_w = max(48, int(round(width / self.zoom)))
        crop_h = max(48, int(round(height / self.zoom)))
        x0 = int(round(self.cx * width - crop_w / 2.0))
        y0 = int(round(self.cy * height - crop_h / 2.0))
        x0 = max(0, min(width - crop_w, x0))
        y0 = max(0, min(height - crop_h, y0))
        return x0, y0, x0 + crop_w, y0 + crop_h

    def update(self, reading: CompassReading, auto_zoom: bool = True) -> str:
        if not auto_zoom:
            self.zoom = max(1.0, self.zoom - 0.35)
            self.cx += 0.35 * (0.5 - self.cx)
            self.cy += 0.35 * (0.5 - self.cy)
            return "WIDE (LOCKED OFF)"

        dx, dy = reading.steering_xy
        mag = math.hypot(dx, dy)

        if reading.dominant_quadrant is None or reading.edge_hit_rate < self.min_hit_rate:
            self.zoom = max(1.0, self.zoom - self.zoom_out_rate)
            self.cx += 0.18 * (0.5 - self.cx)
            self.cy += 0.18 * (0.5 - self.cy)
            return "SEARCHING"

        # Scale pan step inversely with zoom so the gimbal stays stable when zoomed in
        half_span = 0.5 / self.zoom
        self.cx = float(
            np.clip(self.cx + self.pan_gain * dx * half_span, half_span, 1.0 - half_span)
        )
        self.cy = float(
            np.clip(self.cy + self.pan_gain * dy * half_span, half_span, 1.0 - half_span)
        )

        if mag < 0.48:
            self.zoom = min(self.max_zoom, self.zoom + self.zoom_in_rate)
            return "FOVEA LOCKED" if self.zoom >= 1.8 else "ZOOMING IN"
        if mag > 0.74:
            self.zoom = max(1.0, self.zoom - 0.5 * self.zoom_out_rate)
            return "RE-CENTERING"
        return "TRACKING"


def run_foveated_webcam_demo(
    device_index: int = 0,
    size: int = 16,
    shots: int = 256,
    use_dshow: bool = False,
) -> None:
    """Run live closed-loop Quantum Foveated Zoom on a webcam."""
    import cv2

    sim = AerSimulator()
    cfg = CompassConfig(
        size=(size, size),
        num_intensity_bits=2,
        threshold=1,
        backend_mode="axis_separated" if size >= 16 else "unified",
        shots=shots,
        blur_radius=0.6,
        bg_gain=2.0,
    )
    gimbal = FoveatedGimbal()
    background_gray: np.ndarray | None = None
    auto_zoom = True
    inspect_edges = False

    n_bits = int(math.log2(size))
    circuit_qubits = (2 * n_bits + 2 * cfg.num_intensity_bits + 3) if cfg.backend_mode == "axis_separated" else 20

    print(
        f"Starting Quantum Foveated Zoom ({size}x{size}, {circuit_qubits} qubits, "
        f"3 measured tracking qubits)..."
    )
    print(
        "Controls: [b] capture bg | [c] clear bg | [z] toggle auto-zoom | "
        "[e] toggle fovea edge inspect | [r] reset zoom | [q] quit"
    )

    with OpenCVCameraSource(device_index=device_index, use_dshow=use_dshow) as cam:
        for frame in cam.frames():
            t_loop = perf_counter()
            rgb = frame.data
            h, w = rgb.shape[:2]
            x0, y0, x1, y1 = gimbal.crop_box(h, w)

            crop_rgb = rgb[y0:y1, x0:x1]
            crop_frame = ImageFrame(
                data=crop_rgb,
                layout="HWC",
                source_id=f"{frame.source_id}:fovea",
            )
            bg_crop = None if background_gray is None else background_gray[y0:y1, x0:x1]

            reading = run_quantum_compass(
                crop_frame,
                config=cfg,
                background_gray=bg_crop,
                simulator=sim,
            )
            state_label = gimbal.update(reading, auto_zoom=auto_zoom)

            fovea_edges = None
            if inspect_edges:
                fovea_edges = reconstruct_fovea_edges(
                    reading.quantized_grid,
                    threshold=cfg.threshold,
                    num_intensity_bits=cfg.num_intensity_bits,
                    simulator=sim,
                    shots=1024,
                )

            loop_s = perf_counter() - t_loop
            fps = 1.0 / max(1e-6, loop_s)

            # Left panel: full wide camera view with live fovea bounding box
            wide_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            box_color = (0, 255, 140) if state_label == "FOVEA LOCKED" else (0, 200, 255)
            cv2.rectangle(wide_bgr, (x0, y0), (x1, y1), box_color, 2)
            cv2.putText(
                wide_bgr,
                f"FOVEA {gimbal.zoom:.2f}x ({state_label})",
                (x0 + 6, max(22, y0 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                box_color,
                2,
            )

            # Steering vector drawn inside the active crop
            fcx, fcy = (x0 + x1) // 2, (y0 + y1) // 2
            dx, dy = reading.steering_xy
            tip = (
                int(fcx + dx * (x1 - x0) * 0.35),
                int(fcy + dy * (y1 - y0) * 0.35),
            )
            cv2.arrowedLine(wide_bgr, (fcx, fcy), tip, (0, 255, 120), 3, tipLength=0.25)

            # Right panel: Zoomed RGB crop (top) + NEQR Grid / Quantum Edges (bottom)
            panel_w = 280
            panel = np.full((h, panel_w, 3), 24, dtype=np.uint8)
            tile_sz = min(panel_w - 24, (h - 76) // 2)
            px = (panel_w - tile_sz) // 2

            zoom_bgr = cv2.resize(
                cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR),
                (tile_sz, tile_sz),
                interpolation=cv2.INTER_LINEAR,
            )
            panel[26 : 26 + tile_sz, px : px + tile_sz] = zoom_bgr
            cv2.rectangle(panel, (px, 26), (px + tile_sz, 26 + tile_sz), box_color, 1)
            cv2.putText(
                panel,
                f"Fovea RGB ({gimbal.zoom:.2f}x)",
                (px, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (230, 230, 230),
                1,
            )

            y_bot = 52 + tile_sz
            if fovea_edges is not None:
                vis_gray = ((1 - fovea_edges) * 255).astype(np.uint8)
                bot_title = f"Quantum Fovea Edges ({size}x{size})"
            else:
                max_lvl = (1 << cfg.num_intensity_bits) - 1
                vis_gray = (reading.quantized_grid * (255 // max_lvl)).astype(np.uint8)
                bot_title = f"NEQR Input ({size}x{size}, q={cfg.num_intensity_bits})"

            vis_bgr = cv2.cvtColor(
                cv2.resize(vis_gray, (tile_sz, tile_sz), interpolation=cv2.INTER_NEAREST),
                cv2.COLOR_GRAY2BGR,
            )
            panel[y_bot : y_bot + tile_sz, px : px + tile_sz] = vis_bgr
            cv2.rectangle(panel, (px, y_bot), (px + tile_sz, y_bot + tile_sz), (200, 200, 200), 1)
            cv2.putText(
                panel,
                bot_title,
                (px, y_bot - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (230, 230, 230),
                1,
            )

            # Combine panels + status bar
            canvas = np.hstack([wide_bgr, panel])
            bg_tag = "BG-SUB" if background_gray is not None else "RAW"
            zoom_tag = "ZOOM:ON" if auto_zoom else "ZOOM:OFF"
            edge_tag = "EDGES:ON" if inspect_edges else "3Q-ONLY"
            status = (
                f"{circuit_qubits}q NEQR | {fps:.1f} FPS ({loop_s*1000:.0f} ms) | "
                f"{bg_tag} | {zoom_tag} | {edge_tag} | Hit: {100*reading.edge_hit_rate:4.1f}%"
            )
            cv2.rectangle(canvas, (0, h - 30), (w, h), (18, 18, 18), -1)
            cv2.putText(
                canvas,
                status,
                (10, h - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            cv2.imshow("Quantum Foveated Zoom (Closed-Loop)", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("b"):
                background_gray = frame_to_gray_float(frame)
                print("Captured full-frame static background.")
            elif key == ord("c"):
                background_gray = None
                print("Cleared background.")
            elif key == ord("z"):
                auto_zoom = not auto_zoom
                print(f"Auto-zoom: {'ON' if auto_zoom else 'OFF'}")
            elif key == ord("e"):
                inspect_edges = not inspect_edges
                print(f"Fovea edge readout: {'ON' if inspect_edges else 'OFF'}")
            elif key == ord("r"):
                gimbal.reset()
                print("Reset gimbal to wide view.")

    cv2.destroyAllWindows()


# ============================================================================
# 2. Closed-Loop Quantum Reactive Drone Arena
# ============================================================================

class QuantumDroneArena:
    """2D top-down simulator steered by real 3-qubit NEQR compass circuits."""

    def __init__(self, world_size: int = 540, sensor_radius: int = 78) -> None:
        self.world_size = world_size
        self.sensor_radius = sensor_radius
        self.drone_radius = 12.0
        self.speed = 115.0
        self.rng = np.random.default_rng(7)

        self.mode: ArenaMode = "avoid"
        self.quantum_avoid_on: bool = True
        self.obstacles: list[tuple[float, float, float]] = []
        self.pos = np.array([75.0, float(world_size - 75)], dtype=float)
        self.vel = np.array([self.speed, 0.0], dtype=float)
        self.goal = np.array([float(world_size - 75), 75.0], dtype=float)
        self.beacon_t = 0.0
        self.trail: deque[tuple[int, int]] = deque(maxlen=160)

        self.goals_reached = 0
        self.collisions = 0
        self._collision_cooldown = 0.0
        self.reset_course()

    def reset_course(self) -> None:
        s = float(self.world_size)
        self.obstacles = [
            (0.32 * s, 0.68 * s, 30.0),
            (0.52 * s, 0.50 * s, 36.0),
            (0.70 * s, 0.34 * s, 30.0),
            (0.28 * s, 0.32 * s, 28.0),
            (0.68 * s, 0.72 * s, 32.0),
            (0.46 * s, 0.22 * s, 24.0),
            (0.80 * s, 0.54 * s, 25.0),
        ]
        self.pos = np.array([0.14 * s, 0.86 * s], dtype=float)
        self.vel = np.array([self.speed * 0.7, -self.speed * 0.7], dtype=float)
        self.goal = np.array([0.86 * s, 0.14 * s], dtype=float)
        self.trail.clear()
        self.goals_reached = 0
        self.collisions = 0
        self._collision_cooldown = 0.0

    def _spawn_new_goal(self) -> None:
        margin = 55.0
        for _ in range(100):
            cand = self.rng.uniform(margin, self.world_size - margin, size=2)
            if np.linalg.norm(cand - self.pos) < self.world_size * 0.45:
                continue
            if all(
                math.hypot(cand[0] - ox, cand[1] - oy) > orad + 36.0
                for ox, oy, orad in self.obstacles
            ):
                self.goal = cand
                return

    def render_local_sensor(self) -> np.ndarray:
        """Render the drone's egocentric grayscale sensor patch (2R x 2R)."""
        import cv2

        r = self.sensor_radius
        side = 2 * r
        patch = np.full((side, side), 240, dtype=np.uint8)
        px, py = float(self.pos[0]), float(self.pos[1])

        if self.mode == "avoid":
            # Arena walls appear dark when inside the drone's sensor box
            left_wall = int(round(r - px))
            right_wall = int(round(r + (self.world_size - px)))
            top_wall = int(round(r - py))
            bot_wall = int(round(r + (self.world_size - py)))

            if left_wall > 0:
                patch[:, : min(side, left_wall)] = 15
            if right_wall < side:
                patch[:, max(0, right_wall) :] = 15
            if top_wall > 0:
                patch[: min(side, top_wall), :] = 15
            if bot_wall < side:
                patch[max(0, bot_wall) :, :] = 15

            for ox, oy, orad in self.obstacles:
                lx = int(round(ox - px + r))
                ly = int(round(oy - py + r))
                if -orad <= lx <= side + orad and -orad <= ly <= side + orad:
                    cv2.circle(patch, (lx, ly), int(round(orad)), 15, -1)
        else:
            # Pursuit mode: drone ONLY sees the moving beacon in its sensor box
            bx = int(round(self.goal[0] - px + r))
            by = int(round(self.goal[1] - py + r))
            cv2.circle(patch, (bx, by), 22, 15, -1)

        return patch

    def step(self, reading: CompassReading, dt: float) -> tuple[float, float]:
        """Advance drone physics using the 3-qubit quantum compass output."""
        dt = min(0.15, max(0.01, dt))
        self._collision_cooldown = max(0.0, self._collision_cooldown - dt)

        dx, dy = reading.steering_xy
        q_vec = np.array([dx, dy], dtype=float)
        applied_q = np.zeros(2, dtype=float)

        if self.mode == "avoid":
            to_goal = self.goal - self.pos
            goal_dist = float(np.linalg.norm(to_goal))
            u_goal = to_goal / max(1e-6, goal_dist)

            if self.quantum_avoid_on and reading.edge_hit_rate > 0.015 and np.linalg.norm(q_vec) > 1e-3:
                repulse = -q_vec
                # Pick tangential dodge direction aligned with the goal to avoid stalls
                t_left = np.array([-dy, dx], dtype=float)
                t_right = np.array([dy, -dx], dtype=float)
                tangent = t_left if float(np.dot(t_left, u_goal)) >= float(np.dot(t_right, u_goal)) else t_right

                weight = min(2.6, reading.edge_hit_rate * 9.5)
                applied_q = weight * (1.45 * repulse + 0.85 * tangent)

            desired = u_goal + applied_q
            d_norm = float(np.linalg.norm(desired))
            u_dir = desired / max(1e-6, d_norm)

            self.vel = 0.60 * self.vel + 0.40 * (u_dir * self.speed)
            self.pos += self.vel * dt

            if goal_dist < 24.0:
                self.goals_reached += 1
                self._spawn_new_goal()
        else:
            # Move beacon along a smooth figure-8 path; drone tracks ONLY via quantum (dx, dy)
            self.beacon_t += dt * 0.42
            mid = self.world_size * 0.5
            amp = self.world_size * 0.30
            self.goal = np.array(
                [
                    mid + amp * math.sin(self.beacon_t),
                    mid + amp * 0.65 * math.sin(2.0 * self.beacon_t),
                ],
                dtype=float,
            )

            if reading.edge_hit_rate > 0.015 and np.linalg.norm(q_vec) > 1e-3:
                u_dir = q_vec / float(np.linalg.norm(q_vec))
                applied_q = u_dir * 1.5
                self.vel = 0.55 * self.vel + 0.45 * (u_dir * self.speed * 1.25)
            else:
                # Slow circular search when target is outside the local sensor box
                angle = math.atan2(self.vel[1], self.vel[0]) + 1.4 * dt
                self.vel = np.array([math.cos(angle), math.sin(angle)]) * (self.speed * 0.65)
            self.pos += self.vel * dt

        # Clamp inside arena bounds
        pad = self.drone_radius + 2.0
        self.pos[0] = float(np.clip(self.pos[0], pad, self.world_size - pad))
        self.pos[1] = float(np.clip(self.pos[1], pad, self.world_size - pad))

        # Resolve physical collisions in avoidance mode
        if self.mode == "avoid":
            for ox, oy, orad in self.obstacles:
                diff = self.pos - np.array([ox, oy], dtype=float)
                dist = float(np.linalg.norm(diff))
                min_dist = orad + self.drone_radius
                if dist < min_dist:
                    normal = diff / max(1e-6, dist)
                    self.pos = np.array([ox, oy], dtype=float) + normal * min_dist
                    if self._collision_cooldown <= 0.0:
                        self.collisions += 1
                        self._collision_cooldown = 0.6

        self.trail.append((int(round(self.pos[0])), int(round(self.pos[1]))))
        return float(applied_q[0]), float(applied_q[1])


def run_arena_demo(size: int = 8, shots: int = 256) -> None:
    """Launch the interactive Closed-Loop Quantum Drone Arena."""
    import cv2

    sim = AerSimulator()
    cfg = CompassConfig(
        size=(size, size),
        num_intensity_bits=2,
        threshold=1,
        backend_mode="axis_separated",
        shots=shots,
        blur_radius=0.0,
    )
    arena = QuantumDroneArena()
    n_bits = int(math.log2(size))
    circuit_qubits = 2 * n_bits + 2 * cfg.num_intensity_bits + 3

    window_name = "Closed-Loop Quantum Drone Arena (3-Qubit Compass)"
    cv2.namedWindow(window_name)

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if x >= arena.world_size or y >= arena.world_size:
            return
        if event == cv2.EVENT_LBUTTONDOWN and arena.mode == "avoid":
            arena.goal = np.array([float(x), float(y)], dtype=float)
        elif event == cv2.EVENT_RBUTTONDOWN and arena.mode == "avoid":
            arena.obstacles.append((float(x), float(y), 26.0))

    cv2.setMouseCallback(window_name, on_mouse)

    print(
        f"Starting Quantum Drone Arena ({size}x{size}, {circuit_qubits} qubits, "
        f"3 measured qubits, {shots} shots/tick)..."
    )
    print(
        "Controls: [Left-Click] move goal | [Right-Click] add obstacle | "
        "[a] toggle quantum avoidance | [m] switch Avoid/Pursuit | [r] reset | [q] quit"
    )

    prev_t = perf_counter()
    while True:
        now = perf_counter()
        dt = now - prev_t
        prev_t = now

        sensor_patch = arena.render_local_sensor()
        sensor_frame = ImageFrame(data=sensor_patch, layout="HW", source_id="drone_sensor")
        reading = run_quantum_compass(sensor_frame, config=cfg, simulator=sim)
        qx, qy = arena.step(reading, dt)

        # ---- Draw Left World Canvas ----
        ws = arena.world_size
        world = np.full((ws, ws, 3), 26, dtype=np.uint8)
        for g in range(0, ws, 45):
            cv2.line(world, (g, 0), (g, ws), (38, 38, 42), 1)
            cv2.line(world, (0, g), (ws, g), (38, 38, 42), 1)

        if arena.mode == "avoid":
            for ox, oy, orad in arena.obstacles:
                cv2.circle(world, (int(ox), int(oy)), int(orad), (85, 85, 115), -1)
                cv2.circle(world, (int(ox), int(oy)), int(orad), (160, 160, 200), 2)

        # Drone trail
        pts = list(arena.trail)
        for i in range(1, len(pts)):
            cv2.line(world, pts[i - 1], pts[i], (70, 165, 220), 2)

        # Goal or moving pursuit beacon
        gx, gy = int(round(arena.goal[0])), int(round(arena.goal[1]))
        goal_color = (60, 235, 120) if arena.mode == "avoid" else (0, 200, 255)
        cv2.circle(world, (gx, gy), 14, goal_color, -1)
        cv2.circle(world, (gx, gy), 20, goal_color, 1)

        # Drone + local quantum sensor window
        px, py = int(round(arena.pos[0])), int(round(arena.pos[1]))
        sr = arena.sensor_radius
        cv2.rectangle(world, (px - sr, py - sr), (px + sr, py + sr), (200, 200, 60), 1)
        cv2.circle(world, (px, py), int(arena.drone_radius), (245, 245, 245), -1)

        # Velocity vector (green) & Quantum steering vector (orange-red)
        v_norm = float(np.linalg.norm(arena.vel))
        if v_norm > 1e-3:
            vx_tip = int(px + (arena.vel[0] / v_norm) * 28)
            vy_tip = int(py + (arena.vel[1] / v_norm) * 28)
            cv2.arrowedLine(world, (px, py), (vx_tip, vy_tip), (0, 255, 120), 2, tipLength=0.3)
        if math.hypot(qx, qy) > 0.05:
            q_scale = 26.0 / max(1.0, math.hypot(qx, qy))
            cv2.arrowedLine(
                world,
                (px, py),
                (int(px + qx * q_scale), int(py + qy * q_scale)),
                (50, 120, 255),
                2,
                tipLength=0.3,
            )

        # ---- Draw Right Telemetry Panel ----
        panel_w = 340
        panel = np.full((ws, panel_w, 3), 18, dtype=np.uint8)
        pip_sz = 220
        pip_x = (panel_w - pip_sz) // 2
        pip_y = 36

        max_lvl = (1 << cfg.num_intensity_bits) - 1
        q_vis = (reading.quantized_grid * (255 // max_lvl)).astype(np.uint8)
        q_bgr = cv2.cvtColor(
            cv2.resize(q_vis, (pip_sz, pip_sz), interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_GRAY2BGR,
        )

        # Overlay quadrant lines & compass vector on the drone's quantum sensor grid
        mid_p = pip_sz // 2
        cv2.line(q_bgr, (mid_p, 0), (mid_p, pip_sz), (180, 180, 40), 1)
        cv2.line(q_bgr, (0, mid_p), (pip_sz, mid_p), (180, 180, 40), 1)
        cdx, cdy = reading.steering_xy
        cv2.arrowedLine(
            q_bgr,
            (mid_p, mid_p),
            (int(mid_p + cdx * 80), int(mid_p + cdy * 80)),
            (0, 80, 255) if arena.mode == "avoid" else (0, 255, 120),
            3,
            tipLength=0.28,
        )
        panel[pip_y : pip_y + pip_sz, pip_x : pip_x + pip_sz] = q_bgr
        cv2.rectangle(panel, (pip_x, pip_y), (pip_x + pip_sz, pip_y + pip_sz), (200, 200, 200), 1)
        cv2.putText(
            panel,
            f"Drone Local NEQR ({size}x{size}, 3Q Compass)",
            (22, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 235, 235),
            1,
        )

        fps = 1.0 / max(1e-6, reading.latency_s)
        lines = [
            f"Mode: {'OBSTACLE AVOID' if arena.mode == 'avoid' else 'BLIND PURSUIT'}",
            f"Quantum Avoidance: {'ON' if arena.quantum_avoid_on else 'OFF (BLIND)'}",
            f"Circuit: {circuit_qubits} qubits | Measured: 3 qubits",
            f"Shots: {reading.total_shots} | {fps:.1f} FPS ({reading.latency_s*1000:.0f} ms)",
            f"Dominant Edge Quad: {reading.dominant_quadrant or 'NONE'} ({100*reading.edge_hit_rate:4.1f}%)",
            f"Compass (dx, dy): ({cdx:+.2f}, {cdy:+.2f})",
            f"Goals Reached: {arena.goals_reached} | Collisions: {arena.collisions}",
            "",
            "[L-Click] Move goal   [R-Click] Add obstacle",
            "[a] Toggle avoidance  [m] Avoid / Pursuit",
            "[r] Reset course      [q] Quit",
        ]
        y_txt = pip_y + pip_sz + 32
        for idx, text in enumerate(lines):
            color = (0, 240, 150) if idx in (0, 6) else (220, 220, 220)
            if idx == 1 and not arena.quantum_avoid_on:
                color = (80, 90, 255)
            if idx >= 8:
                color = (150, 160, 175)
            cv2.putText(
                panel,
                text,
                (18, y_txt + idx * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46 if idx >= 8 else 0.5,
                color,
                1,
            )

        cv2.imshow(window_name, np.hstack([world, panel]))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("a"):
            arena.quantum_avoid_on = not arena.quantum_avoid_on
        elif key == ord("m"):
            arena.mode = "pursuit" if arena.mode == "avoid" else "avoid"
            arena.trail.clear()
            if arena.mode == "pursuit":
                # Place beacon near the drone so it starts inside the sensor box
                arena.goal = arena.pos + np.array([35.0, -25.0])
        elif key == ord("r"):
            arena.reset_course()

    cv2.destroyAllWindows()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Closed-Loop Active Quantum Vision Demos")
    parser.add_argument(
        "--demo",
        choices=("foveated", "arena"),
        default="foveated",
        help="Choose 'foveated' (webcam zoom gimbal) or 'arena' (drone simulator)",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index for foveated mode")
    parser.add_argument("--size", type=int, default=None, help="Grid size (8 or 16)")
    parser.add_argument("--shots", type=int, default=256, help="Measurement shots per tick")
    parser.add_argument("--dshow", action="store_true", help="Use Windows DirectShow backend")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.demo == "foveated":
        grid_size = 16 if args.size is None else args.size
        run_foveated_webcam_demo(
            device_index=args.camera,
            size=grid_size,
            shots=args.shots,
            use_dshow=args.dshow,
        )
    else:
        grid_size = 8 if args.size is None else args.size
        run_arena_demo(size=grid_size, shots=args.shots)