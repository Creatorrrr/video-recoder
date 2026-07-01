#!/usr/bin/env python3
"""GUI viewer for the main data streams exposed by an OAK-D Lite camera."""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import depthai as dai
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk

try:
    import sounddevice as sd
except Exception:  # noqa: BLE001 - audio capture is optional.
    sd = None


STREAM_TITLES = {
    "rgb": "RGB",
    "left": "Left Mono",
    "right": "Right Mono",
    "depth": "Depth",
    "disparity": "Disparity",
}

USB_SPEED_LABELS = {
    "LOW": "LOW (USB 1.x low speed)",
    "FULL": "FULL (USB 1.1)",
    "HIGH": "HIGH (USB 2.0)",
    "SUPER": "SUPER (USB 3.x)",
    "SUPER_PLUS": "SUPER_PLUS (USB 3.x+)",
    "UNKNOWN": "UNKNOWN",
}

RECORDING_SCHEMA_VERSION = 4
DEFAULT_RECORDINGS_DIR = Path("recordings")
FRAME_STREAMS = {"rgb", "left", "right", "depth", "disparity"}
AUDIO_STREAM = "respeaker_audio"
AUDIO_STREAMS = {AUDIO_STREAM}
RESPEAKER_CHANNEL_MAP_6CH = [
    "processed_auto_select",
    "raw_mic_0",
    "raw_mic_2",
    "asr_or_aec_residual_3",
    "raw_mic_1",
    "raw_mic_3",
]
RESPEAKER_CHANNEL_MAP_2CH = ["conference_processed", "asr_auto_select"]
DROP_COUNT_SCOPE = (
    "RecorderThread submit/write failures only: recorder_queue_full and write_error. "
    "DepthAI non-blocking output queue overwrites before tryGet are not counted here."
)

try:
    cv2.setNumThreads(1)
except cv2.error:
    pass


@dataclasses.dataclass(frozen=True)
class ViewerConfig:
    fps: float = 30.0
    rgb_width: int = 640
    rgb_height: int = 360
    stereo_decimation_factor: int = 1
    max_depth_mm: int = 8000
    queue_size: int = 4
    enable_imu: bool = True
    display_fps: float = 30.0
    playback_display_fps: float = 10.0
    telemetry_fps: float = 4.0
    enable_audio: bool = True
    audio_device_substring: str = "reSpeaker XVF3800"
    audio_sample_rate: int = 16000
    audio_channels: int = 0
    audio_chunk_seconds: float = 0.5
    auto_start: bool = False
    smoke_seconds: float = 0.0
    record_smoke_seconds: float = 0.0
    playback_smoke_path: str | None = None


@dataclasses.dataclass(frozen=True)
class StreamSample:
    type: str
    stream: str
    sequence_num: int | None
    ts_device_ns: int | None
    ts_host_ns: int | None
    host_received_ns: int
    payload: Any
    metadata: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class RecordingSessionInfo:
    path: Path
    label: str
    sort_ns: int


class FrameRateMeter:
    def __init__(self) -> None:
        self._last = time.monotonic()
        self._frames = 0
        self.fps = 0.0

    def tick(self) -> float:
        self._frames += 1
        now = time.monotonic()
        elapsed = now - self._last
        if elapsed >= 1.0:
            self.fps = self._frames / elapsed
            self._frames = 0
            self._last = now
        return self.fps


class VideoPanel(ttk.Frame):
    def __init__(self, parent: tk.Widget, title: str, width: int = 420, height: int = 260) -> None:
        super().__init__(parent)
        self.width = width
        self.height = height
        self._photo: ImageTk.PhotoImage | None = None

        self.header = ttk.Label(self, text=title)
        self.header.pack(anchor="w")
        self.canvas = tk.Canvas(
            self,
            width=width,
            height=height,
            background="#101214",
            highlightthickness=1,
            highlightbackground="#2a2f35",
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(
            width // 2,
            height // 2,
            text="waiting",
            fill="#858b92",
            font=("TkDefaultFont", 14),
            tags=("placeholder",),
        )

    def show_frame(self, frame: np.ndarray, subtitle: str = "") -> None:
        self.canvas.delete("placeholder")
        rgb = to_rgb_image(frame)
        image = Image.fromarray(rgb)

        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        scale = min(canvas_width / image.width, canvas_height / image.height)
        new_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        image = image.resize(new_size, Image.Resampling.BILINEAR)

        self._photo = ImageTk.PhotoImage(image=image)
        self.canvas.delete("frame")
        self.canvas.create_image(canvas_width // 2, canvas_height // 2, image=self._photo, tags=("frame",))
        if subtitle:
            self.canvas.delete("subtitle")
            self.canvas.create_rectangle(0, canvas_height - 26, canvas_width, canvas_height, fill="#101214", outline="", tags=("subtitle",))
            self.canvas.create_text(8, canvas_height - 13, anchor="w", text=subtitle, fill="#d7dce1", tags=("subtitle",))


class IMUAxesPanel(ttk.Frame):
    def __init__(self, parent: tk.Widget, width: int = 420, height: int = 260) -> None:
        super().__init__(parent)
        self.width = width
        self.height = height
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.last_update: float | None = None

        self.header = ttk.Label(self, text="IMU 3D Axes")
        self.header.pack(anchor="w")
        self.canvas = tk.Canvas(
            self,
            width=width,
            height=height,
            background="#101214",
            highlightthickness=1,
            highlightbackground="#2a2f35",
        )
        self.canvas.pack(fill="both", expand=True)
        self.set_message("waiting")

    def set_message(self, message: str) -> None:
        self.canvas.delete("all")
        canvas_width = max(1, self.canvas.winfo_width() or self.width)
        canvas_height = max(1, self.canvas.winfo_height() or self.height)
        self.canvas.create_text(
            canvas_width // 2,
            canvas_height // 2,
            text=message,
            fill="#858b92",
            font=("TkDefaultFont", 14),
        )

    def update_imu(self, accel: tuple[float, float, float], gyro: tuple[float, float, float]) -> None:
        ax, ay, az = accel
        gx, gy, gz = gyro
        norm = math.sqrt(ax * ax + ay * ay + az * az)
        if norm < 1e-6:
            return

        now = time.monotonic()
        if self.last_update is not None:
            dt = min(0.08, max(0.0, now - self.last_update))
            self.yaw = wrap_angle(self.yaw + gz * dt)
        self.last_update = now

        accel_roll = math.atan2(ay, az)
        accel_pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
        self.roll = smooth_angle(self.roll, accel_roll, 0.16)
        self.pitch = smooth_angle(self.pitch, accel_pitch, 0.16)

        self._draw(accel=(ax / norm, ay / norm, az / norm), gyro=(gx, gy, gz))

    def _draw(self, accel: tuple[float, float, float], gyro: tuple[float, float, float]) -> None:
        self.canvas.delete("all")
        canvas_width = max(1, self.canvas.winfo_width() or self.width)
        canvas_height = max(1, self.canvas.winfo_height() or self.height)
        cx = canvas_width / 2
        cy = canvas_height / 2 + 8
        scale = min(canvas_width, canvas_height) * 0.28

        self._draw_grid(cx, cy, scale)
        axes = {
            "X": ((1.0, 0.0, 0.0), "#ff5a5f"),
            "Y": ((0.0, 1.0, 0.0), "#55d66b"),
            "Z": ((0.0, 0.0, 1.0), "#4da3ff"),
        }
        for label, (vector, color) in axes.items():
            rotated = rotate_vector(vector, self.roll, self.pitch, self.yaw)
            neg = tuple(-component for component in rotated)
            self._draw_axis(cx, cy, scale, neg, color, "", dash=(3, 4))
            self._draw_axis(cx, cy, scale, rotated, color, label)

        accel_rotated = rotate_vector(accel, self.roll, self.pitch, self.yaw)
        self._draw_axis(cx, cy, scale * 0.85, accel_rotated, "#f4a261", "g")
        self.canvas.create_text(
            10,
            10,
            anchor="nw",
            fill="#d7dce1",
            text=(
                f"roll {math.degrees(self.roll): .1f} deg\n"
                f"pitch {math.degrees(self.pitch): .1f} deg\n"
                f"yaw {math.degrees(self.yaw): .1f} deg"
            ),
        )
        self.canvas.create_text(
            canvas_width - 10,
            canvas_height - 10,
            anchor="se",
            fill="#858b92",
            text=f"gyro rad/s {gyro[0]: .2f}, {gyro[1]: .2f}, {gyro[2]: .2f}",
        )

    def _draw_grid(self, cx: float, cy: float, scale: float) -> None:
        points = [
            project_point((-1, -1, 0), cx, cy, scale),
            project_point((1, -1, 0), cx, cy, scale),
            project_point((1, 1, 0), cx, cy, scale),
            project_point((-1, 1, 0), cx, cy, scale),
        ]
        for index, start in enumerate(points):
            end = points[(index + 1) % len(points)]
            self.canvas.create_line(*start, *end, fill="#2a2f35")

    def _draw_axis(
        self,
        cx: float,
        cy: float,
        scale: float,
        vector: tuple[float, float, float],
        color: str,
        label: str,
        dash: tuple[int, int] | None = None,
    ) -> None:
        end = project_point(vector, cx, cy, scale)
        self.canvas.create_line(cx, cy, *end, fill=color, width=3, arrow=tk.LAST if label else tk.NONE, dash=dash)
        if label:
            label_pos = project_point(vector, cx, cy, scale * 1.12)
            self.canvas.create_text(*label_pos, text=label, fill=color, font=("TkDefaultFont", 13, "bold"))


def to_rgb_image(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def enum_name(value: Any) -> str:
    text = str(value)
    return text.split(".")[-1]


def format_usb_speed(value: Any) -> str:
    name = enum_name(value)
    return USB_SPEED_LABELS.get(name, name)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def smooth_angle(current: float, target: float, alpha: float) -> float:
    return wrap_angle(current + wrap_angle(target - current) * alpha)


def rotate_vector(vector: tuple[float, float, float], roll: float, pitch: float, yaw: float) -> tuple[float, float, float]:
    x, y, z = vector

    cr, sr = math.cos(roll), math.sin(roll)
    y, z = y * cr - z * sr, y * sr + z * cr

    cp, sp = math.cos(pitch), math.sin(pitch)
    x, z = x * cp + z * sp, -x * sp + z * cp

    cy, sy = math.cos(yaw), math.sin(yaw)
    x, y = x * cy - y * sy, x * sy + y * cy
    return x, y, z


def project_point(vector: tuple[float, float, float], cx: float, cy: float, scale: float) -> tuple[float, float]:
    x, y, z = vector
    return cx + scale * (x - 0.45 * z), cy - scale * (y + 0.28 * z)


def safe_getattr_path(obj: Any, path: str, default: Any = None) -> Any:
    current = obj
    for part in path.split("."):
        current = getattr(current, part, default)
        if current is default:
            return default
    return current


def timedelta_to_ns(value: Any) -> int | None:
    if value is None:
        return None
    if hasattr(value, "total_seconds"):
        return int(value.total_seconds() * 1_000_000_000)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def message_sequence(message: Any) -> int | None:
    getter = getattr(message, "getSequenceNum", None)
    if getter is None:
        return None
    try:
        return int(getter())
    except (RuntimeError, TypeError, ValueError):
        return None


def message_timestamps(message: Any) -> tuple[int | None, int | None]:
    ts_device = None
    ts_host = None
    get_device = getattr(message, "getTimestampDevice", None)
    get_host = getattr(message, "getTimestamp", None)
    if get_device is not None:
        try:
            ts_device = timedelta_to_ns(get_device())
        except RuntimeError:
            ts_device = None
    if get_host is not None:
        try:
            ts_host = timedelta_to_ns(get_host())
        except RuntimeError:
            ts_host = None
    return ts_device, ts_host


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dt.timedelta):
        return timedelta_to_ns(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def write_json_line(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(json_safe(record), ensure_ascii=False, sort_keys=True) + "\n")
    handle.flush()


def summarize_stream_timing(frame_count: int, timestamps_ns: list[int | None]) -> dict[str, Any]:
    timestamps = [int(value) for value in timestamps_ns if value is not None]
    summary: dict[str, Any] = {
        "count": int(frame_count),
        "timestamp_count": len(timestamps),
        "first_ts_device_ns": timestamps[0] if timestamps else None,
        "last_ts_device_ns": timestamps[-1] if timestamps else None,
        "duration_s": None,
        "effective_fps": None,
        "median_dt_ms": None,
        "p95_dt_ms": None,
        "min_dt_ms": None,
        "max_dt_ms": None,
        "non_monotonic_intervals": 0,
    }
    if len(timestamps) < 2:
        return summary

    deltas_ns = np.diff(np.array(timestamps, dtype=np.int64))
    deltas_ms = deltas_ns.astype(np.float64) / 1_000_000.0
    positive_duration_s = max(0.0, (timestamps[-1] - timestamps[0]) / 1_000_000_000.0)
    summary.update(
        {
            "duration_s": positive_duration_s,
            "effective_fps": ((len(timestamps) - 1) / positive_duration_s) if positive_duration_s > 0 else None,
            "median_dt_ms": float(np.median(deltas_ms)),
            "p95_dt_ms": float(np.percentile(deltas_ms, 95)),
            "min_dt_ms": float(np.min(deltas_ms)),
            "max_dt_ms": float(np.max(deltas_ms)),
            "non_monotonic_intervals": int(np.count_nonzero(deltas_ns <= 0)),
        }
    )
    return summary


def summarize_sequence_gaps(sequences: list[int | None]) -> dict[str, Any]:
    observed = [int(value) for value in sequences if value is not None]
    summary: dict[str, Any] = {
        "count": len(observed),
        "first_seq": observed[0] if observed else None,
        "last_seq": observed[-1] if observed else None,
        "gap_events": 0,
        "missing_sequences": 0,
        "max_gap": 0,
        "duplicate_sequences": 0,
    }
    if len(observed) < 2:
        return summary

    unique_sorted = sorted(set(observed))
    gaps = [right - left for left, right in zip(unique_sorted, unique_sorted[1:]) if right - left > 1]
    summary.update(
        {
            "gap_events": len(gaps),
            "missing_sequences": int(sum(gap - 1 for gap in gaps)),
            "max_gap": int(max(gaps, default=0)),
            "duplicate_sequences": len(observed) - len(unique_sorted),
        }
    )
    return summary


def depth_to_display(depth: np.ndarray, max_depth_mm: int) -> tuple[np.ndarray, str]:
    valid = depth[depth > 0]
    if valid.size:
        center = depth[depth.shape[0] // 2, depth.shape[1] // 2]
        stats = f"min {int(valid.min())} mm  mean {int(valid.mean())} mm  center {int(center)} mm"
    else:
        stats = "no valid depth"

    clipped = np.clip(depth, 0, max_depth_mm)
    normalized = cv2.convertScaleAbs(clipped, alpha=255.0 / max_depth_mm)
    colorized = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colorized[depth == 0] = (0, 0, 0)
    return colorized, stats


def disparity_to_display(disparity: np.ndarray) -> np.ndarray:
    normalized = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_MAGMA)


def configure_stereo_depth(stereo: Any, config: ViewerConfig) -> None:
    try:
        stereo_preset = dai.node.StereoDepth.PresetMode.DEFAULT
    except AttributeError:
        stereo_preset = dai.node.StereoDepth.PresetMode.HIGH_DENSITY
    stereo.setDefaultProfilePreset(stereo_preset)
    stereo.initialConfig.setMedianFilter(dai.MedianFilter.KERNEL_7x7)
    stereo.setLeftRightCheck(True)
    stereo.setExtendedDisparity(False)
    stereo.setSubpixel(False)

    raw_config = stereo.initialConfig.get()
    raw_config.postProcessing.decimationFilter.decimationFactor = config.stereo_decimation_factor
    stereo.initialConfig.set(raw_config)


def report_to_record(report: Any) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "x": float(getattr(report, "x", 0.0)),
        "y": float(getattr(report, "y", 0.0)),
        "z": float(getattr(report, "z", 0.0)),
        "sequence_num": message_sequence(report),
        "ts_device_ns": message_timestamps(report)[0],
        "ts_host_ns": message_timestamps(report)[1],
        "accuracy": enum_name(getattr(report, "accuracy", "")) if hasattr(report, "accuracy") else None,
    }


def imu_packets_to_records(message: Any) -> list[dict[str, Any]]:
    records = []
    for index, packet in enumerate(getattr(message, "packets", []) or []):
        accel = report_to_record(getattr(packet, "acceleroMeter", None))
        gyro = report_to_record(getattr(packet, "gyroscope", None))
        records.append({"packet_index": index, "accel": accel, "gyro": gyro})
    return records


def imu_records_to_text(records: list[dict[str, Any]]) -> str:
    if not records:
        return "IMU packets unavailable"
    latest = records[-1]
    accel = latest.get("accel")
    gyro = latest.get("gyro")
    lines = []
    if accel is not None:
        lines.append(f"accel raw m/s^2  x={accel['x']: .4f}  y={accel['y']: .4f}  z={accel['z']: .4f}")
    if gyro is not None:
        lines.append(f"gyro raw rad/s   x={gyro['x']: .4f}  y={gyro['y']: .4f}  z={gyro['z']: .4f}")
    lines.append(f"batch packets: {len(records)}")
    return "\n".join(lines)


def imu_latest_vectors(records: list[dict[str, Any]]) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    if not records:
        return None, None
    latest = records[-1]
    accel_record = latest.get("accel")
    gyro_record = latest.get("gyro")
    accel = None
    gyro = None
    if accel_record is not None:
        accel = (float(accel_record["x"]), float(accel_record["y"]), float(accel_record["z"]))
    if gyro_record is not None:
        gyro = (float(gyro_record["x"]), float(gyro_record["y"]), float(gyro_record["z"]))
    return accel, gyro


def system_readings_from_message(message: Any) -> dict[str, float | None]:
    return {
        "chip_temp_avg_c": safe_getattr_path(message, "chipTemperature.average"),
        "ddr_used": safe_getattr_path(message, "ddrMemoryUsage.used"),
        "ddr_total": safe_getattr_path(message, "ddrMemoryUsage.total"),
        "cmx_used": safe_getattr_path(message, "cmxMemoryUsage.used"),
        "cmx_total": safe_getattr_path(message, "cmxMemoryUsage.total"),
        "leon_css_cpu_avg": safe_getattr_path(message, "leonCssCpuUsage.average"),
        "leon_mss_cpu_avg": safe_getattr_path(message, "leonMssCpuUsage.average"),
    }


def system_text_from_readings(readings: dict[str, Any]) -> str:
    lines = []
    temp = readings.get("chip_temp_avg_c")
    ddr_used = readings.get("ddr_used")
    ddr_total = readings.get("ddr_total")
    cmx_used = readings.get("cmx_used")
    cmx_total = readings.get("cmx_total")
    css_cpu = readings.get("leon_css_cpu_avg")
    mss_cpu = readings.get("leon_mss_cpu_avg")
    if temp is not None:
        lines.append(f"chip temp avg: {float(temp):.1f} C")
    if css_cpu is not None:
        lines.append(f"LEON CSS CPU: {float(css_cpu) * 100:.1f}%")
    if mss_cpu is not None:
        lines.append(f"LEON MSS CPU: {float(mss_cpu) * 100:.1f}%")
    if ddr_used is not None and ddr_total:
        lines.append(f"DDR: {format_bytes(float(ddr_used))} / {format_bytes(float(ddr_total))}")
    if cmx_used is not None and cmx_total:
        lines.append(f"CMX: {format_bytes(float(cmx_used))} / {format_bytes(float(cmx_total))}")
    return "\n".join(lines) if lines else "System telemetry unavailable"


def channel_map_for_audio_device(name: str, channels: int) -> list[str] | None:
    if "respeaker" not in name.lower():
        return None
    if channels == 6:
        return RESPEAKER_CHANNEL_MAP_6CH
    if channels == 2:
        return RESPEAKER_CHANNEL_MAP_2CH
    return [f"channel_{index}" for index in range(channels)]


def collect_audio_device_metadata(config: ViewerConfig) -> dict[str, Any]:
    if not config.enable_audio:
        return {"status": "disabled", "label": "Mic array: disabled"}
    if sd is None:
        return {
            "status": "unavailable",
            "label": "Mic array: unavailable (sounddevice missing)",
            "error": "Python package sounddevice is not installed",
        }

    try:
        devices = sd.query_devices()
    except Exception as exc:  # noqa: BLE001 - optional device discovery should not stop video capture.
        return {"status": "error", "label": "Mic array: error", "error": f"{type(exc).__name__}: {exc}"}

    needle = config.audio_device_substring.lower()
    for index, device in enumerate(devices):
        name = str(device.get("name", ""))
        max_input_channels = int(device.get("max_input_channels") or 0)
        if max_input_channels <= 0 or needle not in name.lower():
            continue
        requested_channels = config.audio_channels if config.audio_channels > 0 else max_input_channels
        channels = min(max_input_channels, max(1, int(requested_channels)))
        sample_rate = int(config.audio_sample_rate or device.get("default_samplerate") or 16000)
        try:
            sd.check_input_settings(device=index, channels=channels, samplerate=sample_rate, dtype="int16")
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "error",
                "label": f"Mic array: {name} settings error",
                "name": name,
                "index": index,
                "max_input_channels": max_input_channels,
                "sample_rate": sample_rate,
                "channels": channels,
                "error": f"{type(exc).__name__}: {exc}",
            }

        return {
            "status": "connected",
            "label": f"Mic array: connected {channels}ch @ {sample_rate}Hz",
            "name": name,
            "index": index,
            "hostapi": int(device.get("hostapi", 0)),
            "max_input_channels": max_input_channels,
            "max_output_channels": int(device.get("max_output_channels") or 0),
            "default_samplerate": float(device.get("default_samplerate") or 0.0),
            "sample_rate": sample_rate,
            "channels": channels,
            "dtype": "int16",
            "chunk_seconds": float(config.audio_chunk_seconds),
            "channel_map": channel_map_for_audio_device(name, channels),
        }

    return {
        "status": "not_connected",
        "label": f"Mic array: not connected ({config.audio_device_substring})",
    }


def format_audio_metadata(metadata: dict[str, Any] | None) -> str:
    if not metadata:
        return "Mic array: unknown"
    label = metadata.get("label")
    if label:
        return str(label)
    status = str(metadata.get("status") or "unknown")
    if status == "connected":
        return f"Mic array: connected {metadata.get('channels')}ch @ {metadata.get('sample_rate')}Hz"
    return f"Mic array: {status}"


def dbfs(value: float) -> float:
    if value <= 0:
        return -120.0
    return max(-120.0, 20.0 * math.log10(value / 32768.0))


def audio_monitor_event_from_chunk(audio: np.ndarray, metadata: dict[str, Any], host_received_ns: int) -> dict[str, Any]:
    array = np.asarray(audio)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    frames = int(array.shape[0]) if array.ndim >= 1 else 0
    channels = int(array.shape[1]) if array.ndim >= 2 else int(metadata.get("channels") or 0)
    if frames:
        float_audio = array.astype(np.float64, copy=False)
        rms = np.sqrt(np.mean(float_audio * float_audio, axis=0))
        peak = np.max(np.abs(array.astype(np.int64, copy=False)), axis=0)
    else:
        rms = np.zeros(channels, dtype=np.float64)
        peak = np.zeros(channels, dtype=np.int64)
    sample_offset_start = int(metadata.get("sample_offset") or 0)
    event = {
        "type": "audio_monitor",
        "stream": AUDIO_STREAM,
        "host_received_ns": host_received_ns,
        "chunk_index": int(metadata.get("chunk_index") or 0),
        "sample_offset": sample_offset_start + frames,
        "frames": frames,
        "sample_rate": int(metadata.get("sample_rate") or 0),
        "channels": channels,
        "rms": [float(value) for value in rms.tolist()],
        "rms_dbfs": [round(dbfs(float(value)), 1) for value in rms.tolist()],
        "peak": [int(value) for value in peak.tolist()],
        "capture_status": str(metadata.get("capture_status") or ""),
    }
    event["text"] = audio_monitor_text(event)
    return event


def audio_monitor_text(event: dict[str, Any]) -> str:
    capture_status = str(event.get("capture_status") or "")
    state = "receiving" if not capture_status else f"receiving ({capture_status})"
    sample_rate = int(event.get("sample_rate") or 0)
    frames = int(event.get("frames") or 0)
    channels = int(event.get("channels") or 0)
    chunk_index = int(event.get("chunk_index") or 0)
    sample_offset = int(event.get("sample_offset") or 0)
    duration_ms = (frames / sample_rate * 1000.0) if sample_rate else 0.0
    rms_dbfs = event.get("rms_dbfs") or []
    peak = event.get("peak") or []
    rms_text = ", ".join(f"ch{index}:{float(value):.1f}" for index, value in enumerate(rms_dbfs))
    peak_text = ", ".join(f"ch{index}:{int(value)}" for index, value in enumerate(peak))
    lines = [
        state,
        f"chunk: {chunk_index}  frames: {frames}  {duration_ms:.1f} ms",
        f"sample offset: {sample_offset}",
        f"format: {channels} ch @ {sample_rate} Hz",
        f"rms dBFS: {rms_text or 'n/a'}",
        f"peak: {peak_text or 'n/a'}",
    ]
    return "\n".join(lines)


def audio_status_monitor_text(audio: dict[str, Any]) -> str:
    lines = [format_audio_metadata(audio)]
    if audio.get("status") == "connected":
        channel_map = audio.get("channel_map") or []
        if channel_map:
            lines.append("channels:")
            lines.extend(f"- ch{index}: {name}" for index, name in enumerate(channel_map))
    error = audio.get("error")
    if error:
        lines.append(f"error: {error}")
    return "\n".join(lines)


def audio_playback_metadata(record: dict[str, Any]) -> dict[str, Any]:
    metadata = dict(record.get("metadata") or {})
    for key in ("sample_rate", "channels", "frames"):
        if record.get(key) is not None:
            metadata[key] = record.get(key)
    if "chunk_index" not in metadata:
        metadata["chunk_index"] = record.get("seq") or 0
    if "sample_offset" not in metadata:
        metadata["sample_offset"] = 0
    metadata["capture_status"] = "playback"
    return metadata


def audio_for_output_channels(audio: np.ndarray, output_channels: int) -> np.ndarray:
    array = np.asarray(audio)
    if array.ndim == 0:
        array = array.reshape(1, 1)
    elif array.ndim == 1:
        array = array.reshape(-1, 1)
    elif array.ndim > 2:
        array = array.reshape(array.shape[0], -1)

    if array.dtype != np.int16:
        array = np.clip(array, -32768, 32767).astype(np.int16)

    output_channels = max(1, int(output_channels))
    input_channels = int(array.shape[1])
    if input_channels == output_channels:
        return np.ascontiguousarray(array)
    if output_channels == 1:
        return np.ascontiguousarray(array[:, :1])
    if input_channels == 1:
        return np.ascontiguousarray(np.repeat(array, output_channels, axis=1))
    if input_channels == 2 and output_channels == 2:
        return np.ascontiguousarray(array)
    if output_channels == 2:
        # reSpeaker recordings expose the processed/listenable channel first; duplicate it to stereo.
        return np.ascontiguousarray(np.repeat(array[:, :1], 2, axis=1))
    if input_channels > output_channels:
        return np.ascontiguousarray(array[:, :output_channels])

    repeats = math.ceil(output_channels / input_channels)
    return np.ascontiguousarray(np.tile(array, (1, repeats))[:, :output_channels])


def resample_audio_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate <= 0 or target_rate <= 0 or source_rate == target_rate or audio.shape[0] == 0:
        return audio

    frame_count = int(audio.shape[0])
    target_frame_count = max(1, int(round(frame_count * target_rate / source_rate)))
    if frame_count == 1:
        return np.repeat(audio, target_frame_count, axis=0)

    source_x = np.arange(frame_count, dtype=np.float64)
    target_x = np.linspace(0, frame_count - 1, target_frame_count, dtype=np.float64)
    output = np.empty((target_frame_count, audio.shape[1]), dtype=np.float64)
    float_audio = audio.astype(np.float64, copy=False)
    for channel in range(audio.shape[1]):
        output[:, channel] = np.interp(target_x, source_x, float_audio[:, channel])
    return np.clip(np.rint(output), -32768, 32767).astype(np.int16)


def sample_base(message: Any, sample_type: str, stream: str) -> dict[str, Any]:
    ts_device_ns, ts_host_ns = message_timestamps(message)
    return {
        "type": sample_type,
        "stream": stream,
        "sequence_num": message_sequence(message),
        "ts_device_ns": ts_device_ns,
        "ts_host_ns": ts_host_ns,
        "host_received_ns": time.monotonic_ns(),
    }


def create_xout(pipeline: dai.Pipeline, stream_name: str) -> dai.node.XLinkOut:
    xout = pipeline.create(dai.node.XLinkOut)
    xout.setStreamName(stream_name)
    return xout


def build_pipeline(config: ViewerConfig, enable_imu: bool) -> tuple[dai.Pipeline, list[str]]:
    pipeline = dai.Pipeline()
    streams = ["rgb", "left", "right", "depth", "disparity", "sysinfo"]

    color = pipeline.create(dai.node.ColorCamera)
    color.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    color.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    color.setPreviewSize(config.rgb_width, config.rgb_height)
    color.setInterleaved(False)
    color.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
    color.setFps(config.fps)
    color.preview.link(create_xout(pipeline, "rgb").input)

    mono_left = pipeline.create(dai.node.MonoCamera)
    mono_right = pipeline.create(dai.node.MonoCamera)
    mono_left.setBoardSocket(dai.CameraBoardSocket.CAM_B)
    mono_right.setBoardSocket(dai.CameraBoardSocket.CAM_C)
    mono_left.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
    mono_right.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
    mono_left.setFps(config.fps)
    mono_right.setFps(config.fps)
    mono_left.out.link(create_xout(pipeline, "left").input)
    mono_right.out.link(create_xout(pipeline, "right").input)

    stereo = pipeline.create(dai.node.StereoDepth)
    configure_stereo_depth(stereo, config)
    mono_left.out.link(stereo.left)
    mono_right.out.link(stereo.right)
    stereo.depth.link(create_xout(pipeline, "depth").input)
    stereo.disparity.link(create_xout(pipeline, "disparity").input)

    sys_logger = pipeline.create(dai.node.SystemLogger)
    sys_logger.setRate(1)
    sys_logger.out.link(create_xout(pipeline, "sysinfo").input)

    if enable_imu:
        imu = pipeline.create(dai.node.IMU)
        imu.enableIMUSensor(
            [dai.IMUSensor.ACCELEROMETER_RAW, dai.IMUSensor.GYROSCOPE_RAW],
            100,
        )
        imu.setBatchReportThreshold(1)
        imu.setMaxBatchReports(10)
        imu.out.link(create_xout(pipeline, "imu").input)
        streams.append("imu")

    return pipeline, streams


class RecordingSession:
    def __init__(
        self,
        root_dir: Path,
        config: ViewerConfig,
        device_metadata: dict[str, Any],
        calibration: dict[str, Any] | None,
        audio_metadata: dict[str, Any] | None = None,
    ) -> None:
        root_dir = Path(root_dir)
        root_dir.mkdir(parents=True, exist_ok=True)
        started = dt.datetime.now(dt.UTC)
        mxid = str(device_metadata.get("mxid") or "unknown").replace("/", "_")
        self.path = root_dir / f"session_{started.strftime('%Y%m%d_%H%M%S')}_{mxid}"
        self.path.mkdir(parents=True, exist_ok=False)
        self.streams_dir = self.path / "streams"
        for stream in FRAME_STREAMS:
            (self.streams_dir / stream).mkdir(parents=True, exist_ok=True)
        for stream in AUDIO_STREAMS:
            (self.streams_dir / stream).mkdir(parents=True, exist_ok=True)

        self.started_at_utc = started.isoformat()
        self.started_monotonic_ns = time.monotonic_ns()
        self.config = config
        self.device_metadata = device_metadata
        self.calibration = calibration
        self.audio_metadata = audio_metadata or {"status": "not_checked", "label": "Mic array: not checked"}
        self.lock = threading.Lock()
        self.frame_counts = {stream: 0 for stream in FRAME_STREAMS}
        self.audio_counts = {stream: 0 for stream in AUDIO_STREAMS}
        self.drop_counts: dict[str, int] = {stream: 0 for stream in FRAME_STREAMS | AUDIO_STREAMS}
        self._stream_timestamps_ns: dict[str, list[int | None]] = {stream: [] for stream in FRAME_STREAMS}
        self._stream_sequences: dict[str, list[int | None]] = {stream: [] for stream in FRAME_STREAMS}
        self._audio_timestamps_ns: dict[str, list[int | None]] = {stream: [] for stream in AUDIO_STREAMS}
        self.event_count = 0
        self.closed = False

        self.events_file = (self.path / "events.jsonl").open("a", encoding="utf-8")
        self.imu_file = (self.path / "imu.jsonl").open("a", encoding="utf-8")
        self.system_file = (self.path / "system.jsonl").open("a", encoding="utf-8")
        self.audio_file = (self.path / "audio.jsonl").open("a", encoding="utf-8")
        self._write_metadata(status="recording")

    def _frame_stream_names(self) -> list[str]:
        streams = set(FRAME_STREAMS)
        streams.update(self.frame_counts)
        streams.update(self._stream_timestamps_ns)
        streams.update(self._stream_sequences)
        return sorted(streams)

    def _stream_stats(self) -> dict[str, Any]:
        return {
            stream: summarize_stream_timing(
                self.frame_counts.get(stream, 0),
                self._stream_timestamps_ns.get(stream, []),
            )
            for stream in self._frame_stream_names()
        }

    def _seq_gap_stats(self) -> dict[str, Any]:
        return {
            stream: summarize_sequence_gaps(self._stream_sequences.get(stream, []))
            for stream in self._frame_stream_names()
        }

    def _audio_stats(self) -> dict[str, Any]:
        return {
            stream: summarize_stream_timing(
                self.audio_counts.get(stream, 0),
                self._audio_timestamps_ns.get(stream, []),
            )
            for stream in sorted(AUDIO_STREAMS)
        }

    def _write_metadata(self, status: str) -> None:
        metadata = {
            "schema_version": RECORDING_SCHEMA_VERSION,
            "status": status,
            "started_at_utc": self.started_at_utc,
            "ended_at_utc": dt.datetime.now(dt.UTC).isoformat() if status == "closed" else None,
            "started_monotonic_ns": self.started_monotonic_ns,
            "ended_monotonic_ns": time.monotonic_ns() if status == "closed" else None,
            "depthai_version": getattr(dai, "__version__", "unknown"),
            "viewer_config": dataclasses.asdict(self.config),
            "recording": {
                "shape_policy": "preserve_stream_output_shape",
                "stereo_decimation_factor": self.config.stereo_decimation_factor,
                "sync_policy": "realtime_consumed",
                "streams_are_rate_independent": True,
                "output_queue": {
                    "blocking": False,
                    "max_size": self.config.queue_size,
                },
                "drop_count_scope": DROP_COUNT_SCOPE,
            },
            "device": self.device_metadata,
            "calibration": self.calibration,
            "audio": self.audio_metadata,
            "frame_counts": dict(self.frame_counts),
            "audio_counts": dict(self.audio_counts),
            "drop_counts": dict(self.drop_counts),
            "stream_stats": self._stream_stats(),
            "seq_gap_stats": self._seq_gap_stats(),
            "audio_stats": self._audio_stats(),
            "event_count": self.event_count,
            "streams": sorted(FRAME_STREAMS),
            "audio_streams": sorted(AUDIO_STREAMS),
            "storage": {
                "frames": "streams/<stream>/<counter>_seq<sequence>.npy",
                "audio": "streams/respeaker_audio/<counter>_chunk<chunk_index>.npy",
                "timeline": "events.jsonl",
                "imu": "imu.jsonl",
                "system": "system.jsonl",
                "audio_events": "audio.jsonl",
            },
        }
        (self.path / "metadata.json").write_text(
            json.dumps(json_safe(metadata), ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def record(self, sample: StreamSample) -> None:
        if sample.type == "frame":
            self._record_frame(sample)
        elif sample.type == "audio":
            self._record_audio(sample)
        elif sample.type == "imu":
            self._record_imu(sample)
        elif sample.type == "system":
            self._record_system(sample)

    def _base_event(self, sample: StreamSample) -> dict[str, Any]:
        return {
            "type": sample.type,
            "stream": sample.stream,
            "seq": sample.sequence_num,
            "ts_device_ns": sample.ts_device_ns,
            "ts_host_ns": sample.ts_host_ns,
            "host_received_ns": sample.host_received_ns,
            "metadata": sample.metadata,
        }

    def _record_frame(self, sample: StreamSample) -> None:
        frame = np.asarray(sample.payload)
        stream = sample.stream
        with self.lock:
            index = self.frame_counts.get(stream, 0) + 1
            self.frame_counts[stream] = index
            seq = sample.sequence_num if sample.sequence_num is not None else index
            payload_path = Path("streams") / stream / f"{index:08d}_seq{seq}.npy"
            np.save(self.path / payload_path, frame)
            event = self._base_event(sample)
            event.update(
                {
                    "payload_path": str(payload_path),
                    "shape": list(frame.shape),
                    "dtype": str(frame.dtype),
                }
            )
            write_json_line(self.events_file, event)
            self._stream_timestamps_ns.setdefault(stream, []).append(sample.ts_device_ns)
            self._stream_sequences.setdefault(stream, []).append(sample.sequence_num)
            self.event_count += 1

    def _record_audio(self, sample: StreamSample) -> None:
        audio = np.asarray(sample.payload)
        stream = sample.stream
        with self.lock:
            index = self.audio_counts.get(stream, 0) + 1
            self.audio_counts[stream] = index
            chunk_index = int(sample.metadata.get("chunk_index") or index)
            payload_path = Path("streams") / stream / f"{index:08d}_chunk{chunk_index}.npy"
            np.save(self.path / payload_path, audio)
            event = self._base_event(sample)
            event.update(
                {
                    "payload_path": str(payload_path),
                    "shape": list(audio.shape),
                    "dtype": str(audio.dtype),
                    "frames": int(audio.shape[0]) if audio.ndim >= 1 else 0,
                    "sample_rate": sample.metadata.get("sample_rate"),
                    "channels": sample.metadata.get("channels"),
                }
            )
            write_json_line(self.events_file, event)
            write_json_line(self.audio_file, event)
            self._audio_timestamps_ns.setdefault(stream, []).append(
                sample.metadata.get("chunk_start_host_ns", sample.host_received_ns)
            )
            self.event_count += 1

    def _record_imu(self, sample: StreamSample) -> None:
        event = self._base_event(sample)
        event["records"] = sample.payload
        event["packet_count"] = len(sample.payload or [])
        with self.lock:
            write_json_line(self.events_file, event)
            write_json_line(self.imu_file, event)
            self.event_count += 1

    def _record_system(self, sample: StreamSample) -> None:
        event = self._base_event(sample)
        event["readings"] = sample.payload
        event["text"] = system_text_from_readings(sample.payload or {})
        with self.lock:
            write_json_line(self.events_file, event)
            write_json_line(self.system_file, event)
            self.event_count += 1

    def record_drop(self, stream: str, reason: str) -> None:
        with self.lock:
            self.drop_counts[stream] = self.drop_counts.get(stream, 0) + 1
            event = {
                "type": "drop",
                "stream": stream,
                "reason": reason,
                "host_received_ns": time.monotonic_ns(),
                "drop_count": self.drop_counts[stream],
            }
            write_json_line(self.events_file, event)
            self.event_count += 1

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self._write_metadata(status="closed")
            self.events_file.close()
            self.imu_file.close()
            self.system_file.close()
            self.audio_file.close()
            self.closed = True


class RecorderThread(threading.Thread):
    def __init__(self, session: RecordingSession, max_queue_size: int = 256) -> None:
        super().__init__(daemon=True)
        self.session = session
        self.samples: queue.Queue[StreamSample] = queue.Queue(maxsize=max_queue_size)
        self.stop_requested = threading.Event()
        self.write_errors: list[str] = []

    def submit(self, sample: StreamSample) -> bool:
        if self.stop_requested.is_set():
            return False
        try:
            self.samples.put_nowait(sample)
            return True
        except queue.Full:
            self.session.record_drop(sample.stream, "recorder_queue_full")
            return False

    def run(self) -> None:
        while not self.stop_requested.is_set() or not self.samples.empty():
            try:
                sample = self.samples.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self.session.record(sample)
            except Exception as exc:  # noqa: BLE001 - recording must surface write failures.
                self.write_errors.append(f"{type(exc).__name__}: {exc}")
                self.session.record_drop(sample.stream, "write_error")
            finally:
                self.samples.task_done()
        self.session.close()

    def stop(self) -> None:
        self.stop_requested.set()


class AudioCaptureThread(threading.Thread):
    def __init__(self, recorder: RecorderThread, audio_metadata: dict[str, Any], events: queue.Queue[dict[str, Any]]) -> None:
        super().__init__(daemon=True)
        self.recorder = recorder
        self.audio_metadata = audio_metadata
        self.events = events
        self.stop_requested = threading.Event()
        self.chunk_index = 0
        self.sample_offset = 0

    def stop(self) -> None:
        self.stop_requested.set()

    def emit(self, event: dict[str, Any]) -> None:
        try:
            self.events.put_nowait(event)
        except queue.Full:
            pass

    def run(self) -> None:
        if sd is None:
            self.emit({"type": "audio_status", "audio": {"status": "unavailable", "label": "Mic array: unavailable (sounddevice missing)"}})
            return
        try:
            self._run_stream()
        except Exception as exc:  # noqa: BLE001 - optional audio capture must surface errors without stopping video.
            error_metadata = dict(self.audio_metadata)
            error_metadata.update({"status": "error", "label": "Mic array: capture error", "error": f"{type(exc).__name__}: {exc}"})
            self.emit({"type": "audio_status", "audio": error_metadata})

    def _run_stream(self) -> None:
        device_index = int(self.audio_metadata["index"])
        sample_rate = int(self.audio_metadata["sample_rate"])
        channels = int(self.audio_metadata["channels"])
        chunk_seconds = max(0.05, float(self.audio_metadata.get("chunk_seconds") or 0.5))
        blocksize = max(1, int(sample_rate * chunk_seconds))

        def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            audio = np.asarray(indata, dtype=np.int16).copy()
            host_received_ns = time.monotonic_ns()
            duration_ns = int(frames / sample_rate * 1_000_000_000)
            chunk_start_host_ns = host_received_ns - duration_ns
            self.chunk_index += 1
            metadata = {
                "sample_rate": sample_rate,
                "channels": channels,
                "frames": int(frames),
                "chunk_index": self.chunk_index,
                "sample_offset": self.sample_offset,
                "chunk_start_host_ns": chunk_start_host_ns,
                "chunk_end_host_ns": host_received_ns,
                "portaudio_input_adc_time": getattr(time_info, "inputBufferAdcTime", None),
                "portaudio_current_time": getattr(time_info, "currentTime", None),
                "capture_status": str(status) if status else "",
            }
            self.sample_offset += int(frames)
            sample = StreamSample(
                type="audio",
                stream=AUDIO_STREAM,
                sequence_num=self.chunk_index,
                ts_device_ns=None,
                ts_host_ns=chunk_start_host_ns,
                host_received_ns=host_received_ns,
                payload=audio,
                metadata=metadata,
            )
            self.recorder.submit(sample)
            self.emit(audio_monitor_event_from_chunk(audio, metadata, host_received_ns))

        with sd.InputStream(
            device=device_index,
            samplerate=sample_rate,
            channels=channels,
            dtype="int16",
            blocksize=blocksize,
            callback=callback,
        ):
            self.emit({"type": "audio_status", "audio": self.audio_metadata})
            while not self.stop_requested.is_set():
                time.sleep(0.05)


class SoundDevicePlaybackAudioSink:
    def __init__(self, events: queue.Queue[dict[str, Any]]) -> None:
        self.events = events
        self.chunks: queue.Queue[tuple[np.ndarray, dict[str, Any]]] = queue.Queue(maxsize=8)
        self.stop_requested = threading.Event()
        self.worker: threading.Thread | None = None
        self.stream: Any | None = None
        self.output_channels = 0
        self.output_sample_rate = 0
        self.disabled = False
        self.metadata: dict[str, Any] = {}

    def emit(self, event: dict[str, Any]) -> None:
        try:
            self.events.put_nowait(event)
        except queue.Full:
            pass

    def start(self, metadata: dict[str, Any]) -> None:
        self.metadata = dict(metadata or {})
        if sd is None:
            self.disabled = True
            self.emit(
                {
                    "type": "state",
                    "state": "warning",
                    "message": "Playback audio unavailable: Python package sounddevice is not installed",
                }
            )
            return
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def write(self, audio: np.ndarray, record: dict[str, Any]) -> None:
        if self.disabled or self.stop_requested.is_set():
            return
        try:
            self.chunks.put_nowait((np.asarray(audio).copy(), dict(record)))
        except queue.Full:
            self.emit({"type": "state", "state": "warning", "message": "Playback audio queue full; dropping audio chunk"})

    def stop(self) -> None:
        self.stop_requested.set()
        worker = self.worker
        if worker is not None:
            worker.join(timeout=2)
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001 - playback shutdown should be best-effort.
                pass
            self.stream = None

    def _run(self) -> None:
        while not self.stop_requested.is_set() or not self.chunks.empty():
            try:
                audio, record = self.chunks.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                self._write_chunk(audio, record)
            except Exception as exc:  # noqa: BLE001 - keep GUI playback alive if audio output fails.
                self.disabled = True
                self.emit({"type": "state", "state": "warning", "message": f"Playback audio stopped: {type(exc).__name__}: {exc}"})
                self._close_stream()
            finally:
                self.chunks.task_done()
            if self.disabled:
                break
        self._close_stream()

    def _write_chunk(self, audio: np.ndarray, record: dict[str, Any]) -> None:
        metadata = audio_playback_metadata(record)
        source_sample_rate = int(metadata.get("sample_rate") or self.metadata.get("sample_rate") or 16000)
        self._ensure_stream(source_sample_rate)
        output = audio_for_output_channels(audio, self.output_channels)
        output = resample_audio_linear(output, source_sample_rate, self.output_sample_rate)
        self.stream.write(output)

    def _ensure_stream(self, source_sample_rate: int) -> None:
        if self.stream is not None:
            return
        if sd is None:
            raise RuntimeError("sounddevice is not installed")

        output_channels = 1
        output_sample_rate = source_sample_rate
        default_sample_rate = 0
        try:
            output_device = sd.query_devices(kind="output")
            output_channels = min(2, max(1, int(output_device.get("max_output_channels") or 1)))
            default_sample_rate = int(output_device.get("default_samplerate") or 0)
        except Exception:
            output_device = None

        try:
            sd.check_output_settings(channels=output_channels, samplerate=output_sample_rate, dtype="int16")
        except Exception:
            if default_sample_rate <= 0 or default_sample_rate == output_sample_rate:
                raise
            sd.check_output_settings(channels=output_channels, samplerate=default_sample_rate, dtype="int16")
            output_sample_rate = default_sample_rate

        self.output_channels = output_channels
        self.output_sample_rate = output_sample_rate
        self.stream = sd.OutputStream(samplerate=output_sample_rate, channels=output_channels, dtype="int16")
        self.stream.start()

    def _close_stream(self) -> None:
        stream = self.stream
        self.stream = None
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception:  # noqa: BLE001
            pass


class DepthAIWorker(threading.Thread):
    def __init__(self, config: ViewerConfig, events: queue.Queue[dict[str, Any]]) -> None:
        super().__init__(daemon=True)
        self.config = config
        self.events = events
        self.stop_requested = threading.Event()
        self.frame_rates = {name: FrameRateMeter() for name in STREAM_TITLES}
        self.stream_counts: dict[str, int] = {name: 0 for name in STREAM_TITLES}
        self._last_summary = 0.0
        self._last_recording_status = 0.0
        self._last_display_emit = {name: 0.0 for name in STREAM_TITLES}
        self._recording_lock = threading.Lock()
        self._recording_start_root: Path | None = None
        self._recording_stop_requested = False
        self.recorder: RecorderThread | None = None
        self.audio_capture: AudioCaptureThread | None = None
        self.audio_metadata = collect_audio_device_metadata(config)

    def stop(self) -> None:
        self.stop_requested.set()
        self.request_stop_recording()

    def request_start_recording(self, root_dir: Path) -> None:
        with self._recording_lock:
            self._recording_start_root = Path(root_dir)
            self._recording_stop_requested = False

    def request_stop_recording(self) -> None:
        with self._recording_lock:
            self._recording_stop_requested = True

    def recording_stats(self) -> dict[str, Any] | None:
        recorder = self.recorder
        if recorder is None:
            return None
        session = recorder.session
        elapsed = max(0.0, (time.monotonic_ns() - session.started_monotonic_ns) / 1_000_000_000)
        return {
            "path": str(session.path),
            "elapsed": elapsed,
            "frame_counts": dict(session.frame_counts),
            "audio_counts": dict(session.audio_counts),
            "drop_counts": dict(session.drop_counts),
            "queued": recorder.samples.qsize(),
            "write_errors": list(recorder.write_errors),
        }

    def emit(self, event: dict[str, Any]) -> None:
        try:
            self.events.put_nowait(event)
        except queue.Full:
            pass

    def run(self) -> None:
        devices = dai.Device.getAllAvailableDevices()
        if not devices:
            self.emit({"type": "state", "state": "error", "message": "No OAK device detected"})
            return

        attempts = [self.config.enable_imu, False] if self.config.enable_imu else [False]
        seen: set[bool] = set()
        errors: list[str] = []
        for enable_imu in attempts:
            if enable_imu in seen:
                continue
            seen.add(enable_imu)
            for boot_try in range(2):
                try:
                    self._run_device(enable_imu=enable_imu)
                    return
                except RuntimeError as exc:
                    if self.stop_requested.is_set():
                        return
                    message = str(exc)
                    transient = "Failed to boot device" in message or "X_LINK_DEVICE_NOT_FOUND" in message
                    if transient and boot_try == 0:
                        self.emit(
                            {
                                "type": "state",
                                "state": "warning",
                                "message": "Device boot failed once; retrying in 2 seconds",
                            }
                        )
                        time.sleep(2.0)
                        continue
                    errors.append(f"IMU {'on' if enable_imu else 'off'}: {exc}")
                    if enable_imu:
                        self.emit(
                            {
                                "type": "state",
                                "state": "warning",
                                "message": "IMU pipeline failed; retrying without IMU",
                            }
                        )
                        break
                    self.emit({"type": "state", "state": "error", "message": "\n".join(errors)})
                    return
                except Exception as exc:  # noqa: BLE001 - GUI must show unexpected hardware errors.
                    if not self.stop_requested.is_set():
                        self.emit(
                            {
                                "type": "state",
                                "state": "error",
                                "message": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                            }
                        )
                    return

    def _run_device(self, enable_imu: bool) -> None:
        pipeline, stream_names = build_pipeline(self.config, enable_imu=enable_imu)
        self.emit({"type": "state", "state": "connecting", "message": "Connecting to OAK device"})

        with dai.Device(pipeline) as device:
            metadata = collect_device_metadata(device, imu_enabled=enable_imu)
            self.audio_metadata = collect_audio_device_metadata(self.config)
            metadata["audio"] = self.audio_metadata
            calibration = collect_calibration_metadata(device)
            self.emit({"type": "metadata", "metadata": metadata})
            self.emit({"type": "audio_status", "audio": self.audio_metadata})
            self.emit({"type": "state", "state": "running", "message": "Streaming"})

            queues = {
                name: device.getOutputQueue(name=name, maxSize=self.config.queue_size, blocking=False)
                for name in stream_names
            }
            started = time.monotonic()
            while not self.stop_requested.is_set():
                self._process_recording_requests(metadata, calibration)
                self._poll_image_queue("rgb", queues.get("rgb"), "bgr")
                self._poll_image_queue("left", queues.get("left"), "gray")
                self._poll_image_queue("right", queues.get("right"), "gray")
                self._poll_depth_queue(queues.get("depth"))
                self._poll_disparity_queue(queues.get("disparity"))
                self._poll_imu_queue(queues.get("imu"))
                self._poll_system_queue(queues.get("sysinfo"))
                self._emit_summary()

                if self.config.smoke_seconds and time.monotonic() - started >= self.config.smoke_seconds:
                    self.emit({"type": "state", "state": "done", "message": "Smoke test completed"})
                    return
                time.sleep(0.01)
            self._stop_recorder()

    def _process_recording_requests(self, metadata: dict[str, Any], calibration: dict[str, Any] | None) -> None:
        start_root = None
        stop_requested = False
        with self._recording_lock:
            if self._recording_start_root is not None:
                start_root = self._recording_start_root
                self._recording_start_root = None
            if self._recording_stop_requested:
                stop_requested = True
                self._recording_stop_requested = False

        if stop_requested:
            self._stop_recorder()
        if start_root is not None and self.recorder is None:
            try:
                self.audio_metadata = collect_audio_device_metadata(self.config)
                metadata = dict(metadata)
                metadata["audio"] = self.audio_metadata
                self.emit({"type": "audio_status", "audio": self.audio_metadata})
                session = RecordingSession(start_root, self.config, metadata, calibration, self.audio_metadata)
                self.recorder = RecorderThread(session)
                self.recorder.start()
                if self.audio_metadata.get("status") == "connected":
                    self.audio_capture = AudioCaptureThread(self.recorder, self.audio_metadata, self.events)
                    self.audio_capture.start()
                self.emit({"type": "recording", "state": "started", "path": str(session.path)})
            except Exception as exc:  # noqa: BLE001 - GUI must show recording start errors.
                self.emit({"type": "recording", "state": "error", "message": f"{type(exc).__name__}: {exc}"})

    def _stop_recorder(self) -> None:
        recorder = self.recorder
        if recorder is None:
            return
        audio_capture = self.audio_capture
        if audio_capture is not None:
            audio_capture.stop()
            audio_capture.join(timeout=2)
            self.audio_capture = None
        recorder.stop()
        recorder.join(timeout=5)
        stats = self.recording_stats()
        path = str(recorder.session.path)
        self.recorder = None
        self.emit({"type": "recording", "state": "stopped", "path": path, "stats": stats})

    def _emit_recording_status(self) -> None:
        now = time.monotonic()
        if now - self._last_recording_status < 1.0:
            return
        self._last_recording_status = now
        stats = self.recording_stats()
        if stats is not None:
            self.emit({"type": "recording", "state": "active", "stats": stats, "path": stats["path"]})

    def _drain(self, output_queue: Any) -> list[Any]:
        if output_queue is None:
            return []
        messages = []
        while True:
            message = output_queue.tryGet()
            if message is None:
                return messages
            messages.append(message)

    def _submit_sample(self, sample: StreamSample) -> None:
        recorder = self.recorder
        if recorder is not None:
            recorder.submit(sample)

    def _display_due(self, stream: str, fps: float | None = None) -> bool:
        now = time.monotonic()
        fps = max(0.1, fps if fps is not None else self.config.display_fps)
        minimum_interval = 1.0 / fps
        if now - self._last_display_emit.get(stream, 0.0) < minimum_interval:
            return False
        self._last_display_emit[stream] = now
        return True

    def _poll_image_queue(self, name: str, output_queue: Any, mode: str) -> None:
        messages = self._drain(output_queue)
        if not messages:
            return
        self.stream_counts[name] += len(messages)
        should_display = self._display_due(name)
        sample = None
        if self.recorder is not None:
            for message in messages:
                sample = self._image_sample(name, message, mode)
                self._submit_sample(sample)
        elif should_display:
            sample = self._image_sample(name, messages[-1], mode)
        if should_display and sample is not None:
            frame = sample.payload
            fps = self.frame_rates[name].tick()
            self.emit_frame_sample(sample, frame, f"{frame.shape[1]}x{frame.shape[0]}  {fps:.1f} fps")

    def _image_sample(self, name: str, message: Any, mode: str) -> StreamSample:
        frame = message.getCvFrame()
        raw_type = getattr(getattr(message, "getType", lambda: None)(), "name", None)
        base = sample_base(message, "frame", name)
        return StreamSample(
            payload=frame,
            metadata={"mode": mode, "raw_type": raw_type},
            **base,
        )

    def _poll_depth_queue(self, output_queue: Any) -> None:
        messages = self._drain(output_queue)
        if not messages:
            return
        self.stream_counts["depth"] += len(messages)
        should_display = self._display_due("depth")
        sample = None
        if self.recorder is not None:
            for message in messages:
                sample = self._frame_sample("depth", message, "uint16_mm")
                self._submit_sample(sample)
        elif should_display:
            sample = self._frame_sample("depth", messages[-1], "uint16_mm")
        if should_display and sample is not None:
            colorized, stats = depth_to_display(sample.payload, self.config.max_depth_mm)
            fps = self.frame_rates["depth"].tick()
            self.emit_frame_sample(sample, colorized, f"{stats}  {fps:.1f} fps")

    def _poll_disparity_queue(self, output_queue: Any) -> None:
        messages = self._drain(output_queue)
        if not messages:
            return
        self.stream_counts["disparity"] += len(messages)
        should_display = self._display_due("disparity")
        sample = None
        if self.recorder is not None:
            for message in messages:
                sample = self._frame_sample("disparity", message, "raw_disparity")
                self._submit_sample(sample)
        elif should_display:
            sample = self._frame_sample("disparity", messages[-1], "raw_disparity")
        if should_display and sample is not None:
            disparity = sample.payload
            colorized = disparity_to_display(disparity)
            fps = self.frame_rates["disparity"].tick()
            self.emit_frame_sample(sample, colorized, f"{disparity.shape[1]}x{disparity.shape[0]}  {fps:.1f} fps")

    def _frame_sample(self, name: str, message: Any, mode: str) -> StreamSample:
        frame = message.getFrame()
        raw_type = getattr(getattr(message, "getType", lambda: None)(), "name", None)
        base = sample_base(message, "frame", name)
        return StreamSample(
            payload=frame,
            metadata={"mode": mode, "raw_type": raw_type},
            **base,
        )

    def emit_frame_sample(self, sample: StreamSample, frame: np.ndarray, subtitle: str) -> None:
        self.emit(
            {
                "type": "frame",
                "stream": sample.stream,
                "frame": frame,
                "subtitle": subtitle,
                "mode": sample.metadata.get("mode", "bgr"),
                "seq": sample.sequence_num,
                "ts_device_ns": sample.ts_device_ns,
                "ts_host_ns": sample.ts_host_ns,
            }
        )

    def _poll_imu_queue(self, output_queue: Any) -> None:
        messages = self._drain(output_queue)
        if not messages:
            return
        messages_to_process = messages if self.recorder is not None else [messages[-1]]
        samples = []
        for message in messages_to_process:
            records = imu_packets_to_records(message)
            if not records:
                continue
            base = sample_base(message, "imu", "imu")
            sample = StreamSample(payload=records, metadata={}, **base)
            samples.append(sample)
            self._submit_sample(sample)
        if not samples or not self._display_due("imu", self.config.telemetry_fps):
            return
        records = samples[-1].payload
        accel, gyro = imu_latest_vectors(records)
        self.emit(
            {
                "type": "imu",
                "text": imu_records_to_text(records),
                "accel": accel,
                "gyro": gyro,
                "records": records,
            }
        )

    def _poll_system_queue(self, output_queue: Any) -> None:
        messages = self._drain(output_queue)
        if not messages:
            return
        messages = messages if self.recorder is not None else [messages[-1]]
        samples = []
        for message in messages:
            readings = system_readings_from_message(message)
            base = sample_base(message, "system", "system")
            sample = StreamSample(payload=readings, metadata={}, **base)
            samples.append(sample)
            self._submit_sample(sample)
        self.emit({"type": "system", "text": system_text_from_readings(samples[-1].payload)})

    def _emit_summary(self) -> None:
        now = time.monotonic()
        if now - self._last_summary < 1.0:
            return
        self._last_summary = now
        self._emit_recording_status()
        self.emit(
            {
                "type": "summary",
                "text": "\n".join(f"{STREAM_TITLES[name]} frames: {count}" for name, count in self.stream_counts.items()),
            }
        )


def collect_device_metadata(device: dai.Device, imu_enabled: bool) -> dict[str, Any]:
    usb_speed = device.getUsbSpeed()
    metadata: dict[str, Any] = {
        "name": device.getDeviceName() if hasattr(device, "getDeviceName") else "Unknown",
        "mxid": device.getMxId() if hasattr(device, "getMxId") else "Unknown",
        "usb_speed": enum_name(usb_speed),
        "usb_label": format_usb_speed(usb_speed),
        "imu_enabled": imu_enabled,
        "imu_model": "Unknown",
        "bootloader": "Unknown",
        "cameras": [],
    }
    if hasattr(device, "getConnectedIMU"):
        try:
            metadata["imu_model"] = enum_name(device.getConnectedIMU())
        except RuntimeError:
            metadata["imu_model"] = "Unavailable"
    if hasattr(device, "getBootloaderVersion"):
        try:
            bootloader = device.getBootloaderVersion()
            if bootloader:
                metadata["bootloader"] = str(bootloader)
        except RuntimeError:
            metadata["bootloader"] = "Unavailable"
    if hasattr(device, "getConnectedCameraFeatures"):
        for feature in device.getConnectedCameraFeatures():
            metadata["cameras"].append(
                {
                    "socket": enum_name(getattr(feature, "socket", "")),
                    "name": getattr(feature, "name", ""),
                    "sensor": getattr(feature, "sensorName", ""),
                    "size": f"{getattr(feature, 'width', '?')}x{getattr(feature, 'height', '?')}",
                    "types": ", ".join(enum_name(item) for item in getattr(feature, "supportedTypes", [])),
                    "autofocus": bool(getattr(feature, "hasAutofocus", False)),
                }
            )
    return metadata


def collect_calibration_metadata(device: dai.Device) -> dict[str, Any] | None:
    try:
        calibration = device.readCalibration()
    except Exception:  # noqa: BLE001 - calibration is useful but should not block streaming.
        return None
    try:
        eeprom_json = calibration.eepromToJson()
    except Exception:  # noqa: BLE001
        eeprom_json = None

    sockets = [
        dai.CameraBoardSocket.CAM_A,
        dai.CameraBoardSocket.CAM_B,
        dai.CameraBoardSocket.CAM_C,
    ]
    cameras: dict[str, Any] = {}
    for socket in sockets:
        name = enum_name(socket)
        camera_data: dict[str, Any] = {}
        for key, getter in (
            ("default_intrinsics", lambda s=socket: calibration.getDefaultIntrinsics(s)),
            ("distortion_coefficients", lambda s=socket: calibration.getDistortionCoefficients(s)),
            ("fov", lambda s=socket: calibration.getFov(s)),
        ):
            try:
                camera_data[key] = getter()
            except Exception:  # noqa: BLE001
                camera_data[key] = None
        cameras[name] = camera_data

    extrinsics: dict[str, Any] = {}
    for src, dst in (
        (dai.CameraBoardSocket.CAM_B, dai.CameraBoardSocket.CAM_C),
        (dai.CameraBoardSocket.CAM_A, dai.CameraBoardSocket.CAM_B),
        (dai.CameraBoardSocket.CAM_A, dai.CameraBoardSocket.CAM_C),
    ):
        key = f"{enum_name(src)}_to_{enum_name(dst)}"
        try:
            extrinsics[key] = calibration.getCameraExtrinsics(src, dst)
        except Exception:  # noqa: BLE001
            extrinsics[key] = None

    return {
        "eeprom": eeprom_json,
        "cameras": cameras,
        "extrinsics": extrinsics,
    }


def format_bytes(value: float) -> str:
    value = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TB"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def list_recording_sessions(root_dir: Path = DEFAULT_RECORDINGS_DIR) -> list[RecordingSessionInfo]:
    root_dir = Path(root_dir)
    if not root_dir.exists():
        return []

    sessions: list[RecordingSessionInfo] = []
    for metadata_path in root_dir.glob("session_*/metadata.json"):
        session_path = metadata_path.parent
        events_path = session_path / "events.jsonl"
        if not events_path.exists():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        sessions.append(recording_session_info(session_path, metadata, metadata_path))
    return sorted(sessions, key=lambda item: item.sort_ns, reverse=True)


def recording_session_info(session_path: Path, metadata: dict[str, Any], metadata_path: Path) -> RecordingSessionInfo:
    started = str(metadata.get("started_at_utc") or "")
    started_label = started
    sort_ns = metadata_path.stat().st_mtime_ns
    if started:
        try:
            started_dt = dt.datetime.fromisoformat(started.replace("Z", "+00:00"))
            started_label = started_dt.astimezone().strftime("%Y-%m-%d %H:%M:%S")
            sort_ns = int(started_dt.timestamp() * 1_000_000_000)
        except ValueError:
            started_label = started

    frame_counts = metadata.get("frame_counts") or {}
    frame_total = sum(int(value or 0) for value in frame_counts.values())
    event_count = int(metadata.get("event_count") or 0)
    status = str(metadata.get("status") or "unknown")
    label = f"{started_label or session_path.name}  frames={frame_total}  events={event_count}  {status}  {session_path.name}"
    return RecordingSessionInfo(path=session_path.resolve(), label=label, sort_ns=sort_ns)


def playback_event_to_gui(session_path: Path, record: dict[str, Any], max_depth_mm: int) -> dict[str, Any] | None:
    event_type = record.get("type")
    if event_type == "frame":
        payload_path = record.get("payload_path")
        if not payload_path:
            return None
        frame = np.load(session_path / payload_path)
        stream = record.get("stream")
        subtitle_base = f"seq {record.get('seq')}  playback"
        if stream == "depth":
            display_frame, stats = depth_to_display(frame, max_depth_mm)
            subtitle = f"{stats}  {subtitle_base}"
            mode = "bgr"
        elif stream == "disparity":
            display_frame = disparity_to_display(frame)
            subtitle = f"{frame.shape[1]}x{frame.shape[0]}  {subtitle_base}"
            mode = "bgr"
        else:
            display_frame = frame
            subtitle = f"{frame.shape[1]}x{frame.shape[0]}  {subtitle_base}"
            mode = record.get("metadata", {}).get("mode", "bgr")
        return {
            "type": "frame",
            "source": "playback",
            "stream": stream,
            "frame": display_frame,
            "subtitle": subtitle,
            "mode": mode,
            "seq": record.get("seq"),
            "ts_device_ns": record.get("ts_device_ns"),
            "ts_host_ns": record.get("ts_host_ns"),
        }
    if event_type == "imu":
        records = record.get("records", [])
        accel, gyro = imu_latest_vectors(records)
        return {
            "type": "imu",
            "text": imu_records_to_text(records),
            "accel": accel,
            "gyro": gyro,
            "records": records,
        }
    if event_type == "system":
        readings = record.get("readings", {})
        return {"type": "system", "text": record.get("text") or system_text_from_readings(readings)}
    return None


def playback_timestamp_ns(record: dict[str, Any]) -> int | None:
    if record.get("type") == "audio":
        chunk_start_host_ns = (record.get("metadata") or {}).get("chunk_start_host_ns")
        if chunk_start_host_ns is not None:
            return int(chunk_start_host_ns)
    for key in ("host_received_ns", "ts_host_ns", "ts_device_ns"):
        value = record.get(key)
        if value is not None:
            return int(value)
    return None


class PlaybackWorker(threading.Thread):
    def __init__(
        self,
        session_path: Path,
        events: queue.Queue[dict[str, Any]],
        max_depth_mm: int,
        speed: float = 1.0,
        play_audio: bool = True,
        audio_sink_factory: Any | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self.session_path = Path(session_path)
        self.events = events
        self.max_depth_mm = max_depth_mm
        self.speed = max(0.01, speed)
        self.play_audio = play_audio
        self.audio_sink_factory = audio_sink_factory
        self.stop_requested = threading.Event()
        self.pause_requested = threading.Event()

    def stop(self) -> None:
        self.stop_requested.set()

    def pause(self) -> None:
        self.pause_requested.set()

    def resume(self) -> None:
        self.pause_requested.clear()

    def emit(self, event: dict[str, Any]) -> None:
        try:
            self.events.put_nowait(event)
        except queue.Full:
            pass

    def run(self) -> None:
        try:
            self._run_playback()
        except Exception as exc:  # noqa: BLE001 - playback errors must be visible in smoke and GUI.
            self.emit({"type": "state", "state": "error", "message": f"{type(exc).__name__}: {exc}"})

    def _run_playback(self) -> None:
        metadata_path = self.session_path / "metadata.json"
        events_path = self.session_path / "events.jsonl"
        if not metadata_path.exists() or not events_path.exists():
            self.emit({"type": "state", "state": "error", "message": "Playback session is missing metadata.json or events.jsonl"})
            return
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        device_metadata = metadata.get("device") or {"name": "Playback", "mxid": self.session_path.name, "usb_label": "recorded", "usb_speed": "UNKNOWN", "imu_enabled": True, "cameras": []}
        device_metadata = dict(device_metadata)
        audio_metadata = metadata.get("audio") or device_metadata.get("audio") or {}
        if audio_metadata:
            device_metadata["audio"] = audio_metadata
        self.emit({"type": "metadata", "metadata": device_metadata})
        self.emit({"type": "state", "state": "playback", "message": f"Playing {self.session_path.name}"})

        audio_sink = None
        if self.play_audio:
            factory = self.audio_sink_factory or (lambda events: SoundDevicePlaybackAudioSink(events))
            audio_sink = factory(self.events)
            audio_sink.start(audio_metadata)

        try:
            records = [
                (index, record)
                for index, record in enumerate(read_jsonl(events_path))
                if record.get("type") in {"frame", "imu", "system", "audio"}
            ]
            records.sort(key=lambda item: (playback_timestamp_ns(item[1]) is None, playback_timestamp_ns(item[1]) or 0, item[0]))
            previous_ts = None
            for _index, record in records:
                if self.stop_requested.is_set():
                    break
                while self.pause_requested.is_set() and not self.stop_requested.is_set():
                    time.sleep(0.05)
                if self.stop_requested.is_set():
                    break
                ts = playback_timestamp_ns(record)
                if previous_ts is not None and ts is not None:
                    delay = max(0.0, (int(ts) - int(previous_ts)) / 1_000_000_000 / self.speed)
                    if delay:
                        deadline = time.monotonic() + delay
                        while not self.stop_requested.is_set() and not self.pause_requested.is_set():
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            time.sleep(min(0.02, remaining))
                if ts is not None:
                    previous_ts = ts
                if record.get("type") == "audio":
                    self._play_audio_record(record, audio_sink)
                    continue
                gui_event = playback_event_to_gui(self.session_path, record, self.max_depth_mm)
                if gui_event is not None:
                    self.emit(gui_event)
        finally:
            if audio_sink is not None:
                audio_sink.stop()
        self.emit({"type": "state", "state": "done", "message": "Playback finished"})

    def _play_audio_record(self, record: dict[str, Any], audio_sink: Any | None) -> None:
        payload_path = record.get("payload_path")
        if not payload_path:
            return
        audio = np.load(self.session_path / payload_path)
        metadata = audio_playback_metadata(record)
        self.emit(audio_monitor_event_from_chunk(audio, metadata, int(record.get("host_received_ns") or time.monotonic_ns())))
        if audio_sink is not None:
            audio_sink.write(audio, record)


class OakViewerApp:
    def __init__(self, root: tk.Tk, config: ViewerConfig) -> None:
        self.root = root
        self.config = config
        self.events: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=200)
        self.worker: DepthAIWorker | PlaybackWorker | None = None
        self.playback_session: Path | None = None
        self.session_picker: tk.Toplevel | None = None
        self._last_frame_render: dict[str, float] = {}
        self._closing = False
        self.initial_audio_metadata = collect_audio_device_metadata(config)

        self.root.title("OAK-D Lite Data Viewer")
        self.root.geometry("1320x920")
        self.root.minsize(1080, 740)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.state_var = tk.StringVar(value="Idle")
        self.usb_var = tk.StringVar(value="USB: unknown")
        self.device_var = tk.StringVar(value="Device: not connected")
        self.audio_var = tk.StringVar(value=format_audio_metadata(self.initial_audio_metadata))
        self.recording_var = tk.StringVar(value="Recording: off")
        self.playback_var = tk.StringVar(value="Playback: no session")

        self._build_layout()
        self._bind_shortcuts()
        self._bind_macos_app_events()
        self.root.after(40, self.process_events)
        self.show_window()
        if self.config.auto_start:
            self.root.after(300, self.start_worker)

    def show_window(self) -> None:
        self.root.deiconify()
        self.root.update_idletasks()
        self.root.lift()
        self.root.focus_force()
        self.root.attributes("-topmost", True)
        self.root.after(6000, lambda: self.root.attributes("-topmost", False))

    def _build_layout(self) -> None:
        toolbar = ttk.Frame(self.root, padding=(10, 8))
        toolbar.pack(fill="x")

        controls = ttk.Frame(toolbar)
        controls.pack(fill="x")
        status = ttk.Frame(toolbar)
        status.pack(fill="x", pady=(6, 0))

        self.start_button = tk.Button(controls, text="Start", command=self.start_worker, width=9)
        self.start_button.pack(side="left")
        self.stop_button = tk.Button(controls, text="Stop", command=self.stop_worker, width=9)
        self.stop_button.pack(side="left", padx=(8, 12))
        self.record_button = tk.Button(controls, text="Record", command=self.start_recording, width=10)
        self.record_button.pack(side="left")
        self.stop_record_button = tk.Button(controls, text="Stop Rec", command=self.stop_recording, width=10)
        self.stop_record_button.pack(side="left", padx=(8, 12))
        self.load_button = tk.Button(controls, text="Load Session", command=self.load_session, width=13)
        self.load_button.pack(side="left")
        self.play_button = tk.Button(controls, text="Play", command=self.play_session, width=9)
        self.play_button.pack(side="left", padx=(8, 0))
        self.pause_button = tk.Button(controls, text="Pause", command=self.pause_playback, width=9)
        self.pause_button.pack(side="left", padx=(8, 0))
        self.stop_playback_button = tk.Button(controls, text="Stop Playback", command=self.stop_playback, width=14)
        self.stop_playback_button.pack(side="left", padx=(8, 12))
        ttk.Label(status, textvariable=self.state_var).pack(side="left", padx=(0, 16))
        self.usb_label = tk.Label(status, textvariable=self.usb_var, foreground="#d7dce1", background=self.root.cget("background"))
        self.usb_label.pack(side="left", padx=(0, 16))
        ttk.Label(status, textvariable=self.device_var).pack(side="left")
        ttk.Label(status, textvariable=self.audio_var).pack(side="left", padx=(16, 0))
        ttk.Label(status, textvariable=self.recording_var).pack(side="left", padx=(16, 0))
        ttk.Label(status, textvariable=self.playback_var).pack(side="left", padx=(16, 0))

        main = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=0)
        main.rowconfigure(0, weight=1)

        video_grid = ttk.Frame(main)
        video_grid.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        for column in range(2):
            video_grid.columnconfigure(column, weight=1)
        for row in range(3):
            video_grid.rowconfigure(row, weight=1)

        self.panels: dict[str, VideoPanel] = {}
        positions = {
            "rgb": (0, 0),
            "left": (0, 1),
            "right": (1, 0),
            "depth": (1, 1),
            "disparity": (2, 0),
        }
        for stream, position in positions.items():
            panel = VideoPanel(video_grid, STREAM_TITLES[stream])
            panel.grid(row=position[0], column=position[1], sticky="nsew", padx=6, pady=6)
            self.panels[stream] = panel
        self.imu_axes_panel = IMUAxesPanel(video_grid)
        self.imu_axes_panel.grid(row=2, column=1, sticky="nsew", padx=6, pady=6)

        side = ttk.Frame(main, width=330)
        side.grid(row=0, column=1, sticky="ns")
        side.grid_propagate(False)

        self.device_text = self._text_block(side, "Device", height=12)
        self.audio_text = self._text_block(side, "Mic Array", height=7)
        self.imu_text = self._text_block(side, "IMU", height=6)
        self.system_text = self._text_block(side, "System", height=7)
        self.summary_text = self._text_block(side, "Streams", height=8)
        self.set_text(self.audio_text, audio_status_monitor_text(self.initial_audio_metadata))

    def _bind_shortcuts(self) -> None:
        self.root.bind("<Control-r>", lambda _event: self.start_recording())
        self.root.bind("<Control-e>", lambda _event: self.stop_recording())
        self.root.bind("<Control-o>", lambda _event: self.load_session())
        self.root.bind("<Control-p>", lambda _event: self.play_session())
        self.root.bind("<Escape>", lambda _event: self.stop_playback())

    def _bind_macos_app_events(self) -> None:
        try:
            if self.root.tk.call("tk", "windowingsystem") != "aqua":
                return
            self.root.createcommand("::tk::mac::ReopenApplication", self.show_window)
            self.root.createcommand("::tk::mac::Quit", self.on_close)
        except tk.TclError:
            return

    def _text_block(self, parent: tk.Widget, title: str, height: int) -> tk.Text:
        frame = ttk.LabelFrame(parent, text=title, padding=6)
        frame.pack(fill="x", pady=(0, 10))
        text = tk.Text(frame, height=height, width=42, wrap="word", background="#101214", foreground="#d7dce1")
        text.pack(fill="both", expand=True)
        text.insert("1.0", "waiting")
        text.configure(state="disabled")
        return text

    def start_worker(self) -> None:
        if isinstance(self.worker, DepthAIWorker) and self.worker.is_alive():
            return
        if self.worker and self.worker.is_alive():
            self.worker.stop()
        self.state_var.set("Starting")
        self.worker = DepthAIWorker(self.config, self.events)
        self.worker.start()

    def stop_worker(self) -> None:
        if self.worker:
            self.worker.stop()
        self.state_var.set("Stopping")

    def start_recording(self) -> None:
        if not isinstance(self.worker, DepthAIWorker) or not self.worker.is_alive():
            self.start_worker()
        if isinstance(self.worker, DepthAIWorker):
            self.worker.request_start_recording(DEFAULT_RECORDINGS_DIR)
            self.recording_var.set("Recording: starting")

    def stop_recording(self) -> None:
        if isinstance(self.worker, DepthAIWorker):
            self.worker.request_stop_recording()
            self.recording_var.set("Recording: stopping")

    def load_session(self, auto_play: bool = False) -> None:
        self.show_session_picker(auto_play=auto_play)

    def show_session_picker(self, auto_play: bool = False) -> None:
        if self.session_picker is not None and self.session_picker.winfo_exists():
            self.session_picker.lift()
            self.session_picker.focus_force()
            return

        sessions = list_recording_sessions(DEFAULT_RECORDINGS_DIR)
        picker = tk.Toplevel(self.root)
        self.session_picker = picker
        picker.title("Load Recording Session")
        picker.geometry("820x360")
        picker.minsize(620, 280)
        picker.transient(self.root)

        def close_picker() -> None:
            if self.session_picker is picker:
                self.session_picker = None
            picker.destroy()

        picker.protocol("WM_DELETE_WINDOW", close_picker)
        picker.columnconfigure(0, weight=1)
        picker.rowconfigure(1, weight=1)

        ttk.Label(picker, text=f"Recordings: {DEFAULT_RECORDINGS_DIR.resolve()}").grid(row=0, column=0, sticky="w", padx=12, pady=(12, 6))

        if not sessions:
            ttk.Label(picker, text="No saved sessions found").grid(row=1, column=0, sticky="nsew", padx=12, pady=12)
            tk.Button(picker, text="Close", command=close_picker, width=10).grid(row=2, column=0, sticky="e", padx=12, pady=12)
            self.state_var.set("No saved sessions found")
            picker.lift()
            picker.focus_force()
            return

        list_frame = ttk.Frame(picker)
        list_frame.grid(row=1, column=0, sticky="nsew", padx=12, pady=6)
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)

        session_list = tk.Listbox(list_frame, activestyle="dotbox", exportselection=False)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=session_list.yview)
        session_list.configure(yscrollcommand=scrollbar.set)
        session_list.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        for session in sessions:
            session_list.insert("end", session.label)
        session_list.selection_set(0)
        session_list.activate(0)

        buttons = ttk.Frame(picker)
        buttons.grid(row=2, column=0, sticky="e", padx=12, pady=12)

        def choose_session(play_after: bool = False) -> None:
            selection = session_list.curselection()
            if not selection:
                return
            self.set_playback_session(sessions[int(selection[0])].path)
            close_picker()
            if play_after:
                self.play_session()

        session_list.bind("<Double-Button-1>", lambda _event: choose_session(play_after=auto_play))
        tk.Button(buttons, text="Load", command=lambda: choose_session(play_after=False), width=10).pack(side="left")
        tk.Button(buttons, text="Play", command=lambda: choose_session(play_after=True), width=10).pack(side="left", padx=(8, 0))
        tk.Button(buttons, text="Cancel", command=close_picker, width=10).pack(side="left", padx=(8, 0))

        picker.lift()
        picker.focus_force()
        picker.attributes("-topmost", True)
        picker.after(1000, lambda: picker.attributes("-topmost", False))

    def set_playback_session(self, session_path: Path) -> None:
        self.playback_session = Path(session_path)
        self.playback_var.set(f"Playback: {self.playback_session.name}")
        self.state_var.set(f"loaded: {self.playback_session.name}")

    def play_session(self) -> None:
        if isinstance(self.worker, PlaybackWorker) and self.worker.is_alive():
            self.worker.resume()
            self.state_var.set("playback: resumed")
            return
        if self.playback_session is None:
            self.load_session(auto_play=True)
            return
        if self.worker and self.worker.is_alive():
            self.worker.stop()
        self.worker = PlaybackWorker(
            self.playback_session,
            self.events,
            self.config.max_depth_mm,
            play_audio=self.config.enable_audio,
        )
        self.worker.start()

    def pause_playback(self) -> None:
        if isinstance(self.worker, PlaybackWorker) and self.worker.is_alive():
            self.worker.pause()
            self.state_var.set("playback: paused")

    def stop_playback(self) -> None:
        if isinstance(self.worker, PlaybackWorker):
            self.worker.stop()
            self.state_var.set("playback: stopping")

    def process_events(self) -> None:
        batch = []
        while len(batch) < 120:
            try:
                batch.append(self.events.get_nowait())
            except queue.Empty:
                break
        if batch:
            self.handle_event_batch(batch)
        self.root.after(30, self.process_events)

    def handle_event_batch(self, events: list[dict[str, Any]]) -> None:
        latest_frames: dict[str, dict[str, Any]] = {}
        latest_imu: dict[str, Any] | None = None
        latest_system: dict[str, Any] | None = None
        latest_summary: dict[str, Any] | None = None
        latest_audio_monitor: dict[str, Any] | None = None
        immediate: list[dict[str, Any]] = []

        for event in events:
            event_type = event.get("type")
            if event_type == "frame":
                latest_frames[event["stream"]] = event
            elif event_type == "imu":
                latest_imu = event
            elif event_type == "system":
                latest_system = event
            elif event_type == "summary":
                latest_summary = event
            elif event_type == "audio_monitor":
                latest_audio_monitor = event
            else:
                immediate.append(event)

        for event in immediate:
            self.handle_event(event)
        for stream in STREAM_TITLES:
            event = latest_frames.get(stream)
            if event is not None:
                self.handle_event(event)
        if latest_imu is not None:
            self.handle_event(latest_imu)
        if latest_system is not None:
            self.handle_event(latest_system)
        if latest_summary is not None:
            self.handle_event(latest_summary)
        if latest_audio_monitor is not None:
            self.handle_event(latest_audio_monitor)

    def handle_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        if event_type == "frame":
            panel = self.panels.get(event["stream"])
            if panel:
                if not self.should_render_frame(event["stream"], source=event.get("source")):
                    return
                panel.show_frame(event["frame"], event.get("subtitle", ""))
        elif event_type == "metadata":
            self.update_metadata(event["metadata"])
        elif event_type == "imu":
            self.set_text(self.imu_text, event.get("text", ""))
            accel = event.get("accel")
            gyro = event.get("gyro")
            if accel is not None and gyro is not None:
                self.imu_axes_panel.update_imu(accel, gyro)
        elif event_type == "system":
            self.set_text(self.system_text, event.get("text", ""))
        elif event_type == "summary":
            self.set_text(self.summary_text, event.get("text", ""))
        elif event_type == "state":
            state = event.get("state", "")
            message = event.get("message", "")
            self.state_var.set(f"{state}: {message}" if message else state)
        elif event_type == "recording":
            self.update_recording_status(event)
        elif event_type == "audio_status":
            self.update_audio_status(event.get("audio") or {})
        elif event_type == "audio_monitor":
            self.set_text(self.audio_text, event.get("text") or audio_monitor_text(event))

    def should_render_frame(self, stream: str, source: str | None = None) -> bool:
        now = time.monotonic()
        fps = self.config.playback_display_fps if source == "playback" else self.config.display_fps
        minimum_interval = 1.0 / max(0.1, fps)
        last = self._last_frame_render.get(stream)
        if last is not None and now - last < minimum_interval:
            return False
        self._last_frame_render[stream] = now
        return True

    def update_recording_status(self, event: dict[str, Any]) -> None:
        state = event.get("state", "")
        stats = event.get("stats") or {}
        path = event.get("path") or stats.get("path")
        if state == "started":
            self.recording_var.set(f"Recording: {Path(path).name if path else 'started'}")
        elif state == "active":
            drops = sum((stats.get("drop_counts") or {}).values())
            elapsed = float(stats.get("elapsed") or 0.0)
            queued = int(stats.get("queued") or 0)
            audio_chunks = sum((stats.get("audio_counts") or {}).values())
            audio_part = f" audio={audio_chunks}" if audio_chunks else ""
            self.recording_var.set(f"Recording: {elapsed:0.0f}s drops={drops} q={queued}{audio_part}")
        elif state == "stopped":
            self.recording_var.set(f"Recording: saved {Path(path).name if path else ''}")
        elif state == "error":
            self.recording_var.set(f"Recording error: {event.get('message', '')}")

    def update_metadata(self, metadata: dict[str, Any]) -> None:
        self.device_var.set(f"Device: {metadata.get('name')} / {metadata.get('mxid')}")
        self.update_audio_status(metadata.get("audio") or {})
        usb_speed = metadata.get("usb_speed", "UNKNOWN")
        self.usb_var.set(f"USB: {metadata.get('usb_label')}")
        if usb_speed == "HIGH":
            self.usb_label.configure(foreground="#f4a261")
        elif usb_speed in {"SUPER", "SUPER_PLUS"}:
            self.usb_label.configure(foreground="#8bd17c")
        else:
            self.usb_label.configure(foreground="#f07178")
        if metadata.get("imu_enabled"):
            self.imu_axes_panel.set_message("waiting for IMU")
        else:
            self.imu_axes_panel.set_message("IMU unavailable")

        lines = [
            f"name: {metadata.get('name')}",
            f"mxid: {metadata.get('mxid')}",
            f"usb: {metadata.get('usb_label')}",
            f"imu model: {metadata.get('imu_model')}",
            f"imu stream: {'enabled' if metadata.get('imu_enabled') else 'unavailable'}",
            f"bootloader: {metadata.get('bootloader')}",
            f"mic array: {format_audio_metadata(metadata.get('audio') or {})}",
            "",
            "cameras:",
        ]
        for camera in metadata.get("cameras", []):
            lines.append(
                f"- {camera['socket']} {camera['name']} {camera['sensor']} "
                f"{camera['size']} [{camera['types']}] autofocus={camera['autofocus']}"
            )
        self.set_text(self.device_text, "\n".join(lines))

    def update_audio_status(self, audio: dict[str, Any]) -> None:
        self.audio_var.set(format_audio_metadata(audio))
        self.set_text(self.audio_text, audio_status_monitor_text(audio))

    def set_text(self, widget: tk.Text, value: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value or "unavailable")
        widget.configure(state="disabled")

    def on_close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self.stop_worker()
        try:
            self.root.quit()
            self.root.destroy()
        except tk.TclError:
            pass


def run_smoke(config: ViewerConfig) -> int:
    events: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=500)
    worker = DepthAIWorker(config, events)
    worker.start()
    deadline = time.monotonic() + config.smoke_seconds + 8.0
    saw_metadata = False
    frame_counts = {name: 0 for name in STREAM_TITLES}
    telemetry_counts = {"imu": 0, "system": 0}
    last_state = ""

    while time.monotonic() < deadline and worker.is_alive():
        try:
            event = events.get(timeout=0.2)
        except queue.Empty:
            continue
        if event.get("type") == "metadata":
            saw_metadata = True
            metadata = event["metadata"]
            print(f"device={metadata.get('name')} mxid={metadata.get('mxid')} usb={metadata.get('usb_label')}")
            print(format_audio_metadata(metadata.get("audio") or {}))
            print(
                f"imu={'enabled' if metadata.get('imu_enabled') else 'unavailable'} "
                f"model={metadata.get('imu_model')}"
            )
        elif event.get("type") == "frame":
            frame_counts[event["stream"]] += 1
        elif event.get("type") in telemetry_counts:
            telemetry_counts[event["type"]] += 1
        elif event.get("type") == "state":
            last_state = f"{event.get('state')}: {event.get('message')}"
            print(last_state)

    worker.stop()
    worker.join(timeout=3)
    print("frames=" + ", ".join(f"{name}:{count}" for name, count in frame_counts.items()))
    print("telemetry=" + ", ".join(f"{name}:{count}" for name, count in telemetry_counts.items()))
    if not saw_metadata:
        return 2
    if not any(frame_counts.values()):
        return 3
    return 0


def run_record_smoke(config: ViewerConfig) -> int:
    events: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1000)
    worker = DepthAIWorker(config, events)
    worker.start()
    worker.request_start_recording(DEFAULT_RECORDINGS_DIR)

    deadline = time.monotonic() + config.record_smoke_seconds + 20.0
    recording_started = False
    recording_stopped = False
    session_path: Path | None = None
    stop_requested = False
    frame_counts = {name: 0 for name in STREAM_TITLES}

    while time.monotonic() < deadline and worker.is_alive():
        try:
            event = events.get(timeout=0.2)
        except queue.Empty:
            continue
        if event.get("type") == "state":
            print(f"{event.get('state')}: {event.get('message')}")
        elif event.get("type") == "metadata":
            metadata = event["metadata"]
            print(f"device={metadata.get('name')} mxid={metadata.get('mxid')} usb={metadata.get('usb_label')}")
            print(format_audio_metadata(metadata.get("audio") or {}))
        elif event.get("type") == "frame":
            frame_counts[event["stream"]] += 1
        elif event.get("type") == "recording":
            state = event.get("state")
            path = event.get("path")
            if path:
                session_path = Path(path)
            print(f"recording={state} path={path or ''}")
            if state == "started":
                recording_started = True
                stop_at = time.monotonic() + config.record_smoke_seconds
            elif state == "stopped":
                recording_stopped = True
                break
            elif state == "error":
                worker.stop()
                worker.join(timeout=3)
                return 4
        if recording_started and not stop_requested and time.monotonic() >= stop_at:
            worker.request_stop_recording()
            stop_requested = True

    worker.stop()
    worker.join(timeout=5)
    print("frames=" + ", ".join(f"{name}:{count}" for name, count in frame_counts.items()))
    if not recording_started or not recording_stopped or session_path is None:
        return 5
    metadata_path = session_path / "metadata.json"
    events_path = session_path / "events.jsonl"
    if not metadata_path.exists() or not events_path.exists():
        return 6
    recorded_events = read_jsonl(events_path)
    frame_events = [event for event in recorded_events if event.get("type") == "frame"]
    audio_events = [event for event in recorded_events if event.get("type") == "audio"]
    print(f"recorded_session={session_path}")
    print(f"recorded_frame_events={len(frame_events)}")
    print(f"recorded_audio_events={len(audio_events)}")
    return 0 if frame_events else 7


def run_playback_smoke(config: ViewerConfig) -> int:
    if not config.playback_smoke_path:
        return 2
    session_path = Path(config.playback_smoke_path)
    events: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1000)
    worker = PlaybackWorker(session_path, events, config.max_depth_mm, speed=1000.0, play_audio=False)

    saw_metadata = False
    frame_counts = {name: 0 for name in STREAM_TITLES}
    telemetry_counts = {"imu": 0, "system": 0}
    audio_monitor_count = 0
    states = []
    saw_error = False

    def handle_smoke_event(event: dict[str, Any]) -> None:
        nonlocal saw_metadata, audio_monitor_count, saw_error
        if event.get("type") == "metadata":
            saw_metadata = True
        elif event.get("type") == "frame":
            frame_counts[event["stream"]] += 1
        elif event.get("type") in telemetry_counts:
            telemetry_counts[event["type"]] += 1
        elif event.get("type") == "audio_monitor":
            audio_monitor_count += 1
        elif event.get("type") == "state":
            states.append(f"{event.get('state')}: {event.get('message')}")
            if event.get("state") == "error":
                saw_error = True

    worker.start()
    deadline = time.monotonic() + 20.0
    while worker.is_alive() and time.monotonic() < deadline:
        try:
            handle_smoke_event(events.get(timeout=0.05))
        except queue.Empty:
            continue
    if worker.is_alive():
        worker.stop()
        worker.join(timeout=3)
        return 3
    while not events.empty():
        handle_smoke_event(events.get_nowait())
    for state in states:
        print(state)
    print("frames=" + ", ".join(f"{name}:{count}" for name, count in frame_counts.items()))
    print("telemetry=" + ", ".join(f"{name}:{count}" for name, count in telemetry_counts.items()))
    print(f"audio_monitor_events={audio_monitor_count}")
    if not saw_metadata:
        return 4
    if saw_error:
        return 6
    if not any(frame_counts.values()):
        return 5
    return 0


def parse_args() -> ViewerConfig:
    parser = argparse.ArgumentParser(description="Display OAK-D Lite RGB, stereo, depth, IMU, system, and USB data.")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--rgb-width", type=int, default=640)
    parser.add_argument("--rgb-height", type=int, default=360)
    parser.add_argument("--stereo-decimation-factor", type=int, default=1)
    parser.add_argument("--max-depth-mm", type=int, default=8000)
    parser.add_argument("--queue-size", type=int, default=4)
    parser.add_argument("--no-imu", action="store_true")
    parser.add_argument("--display-fps", type=float, default=30.0)
    parser.add_argument("--playback-display-fps", type=float, default=10.0)
    parser.add_argument("--telemetry-fps", type=float, default=4.0)
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--audio-device-substring", default="reSpeaker XVF3800")
    parser.add_argument("--audio-sample-rate", type=int, default=16000)
    parser.add_argument("--audio-channels", type=int, default=0)
    parser.add_argument("--audio-chunk-seconds", type=float, default=0.5)
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--record-smoke", action="store_true")
    parser.add_argument("--playback-smoke")
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    if args.rgb_width <= 0 or args.rgb_height <= 0:
        parser.error("--rgb-width and --rgb-height must be positive")
    if args.stereo_decimation_factor < 1 or args.stereo_decimation_factor > 4:
        parser.error("--stereo-decimation-factor must be between 1 and 4")
    if args.audio_sample_rate <= 0:
        parser.error("--audio-sample-rate must be positive")
    if args.audio_channels < 0:
        parser.error("--audio-channels must be zero for auto or a positive channel count")
    if args.audio_chunk_seconds <= 0:
        parser.error("--audio-chunk-seconds must be positive")
    return ViewerConfig(
        fps=args.fps,
        rgb_width=args.rgb_width,
        rgb_height=args.rgb_height,
        stereo_decimation_factor=args.stereo_decimation_factor,
        max_depth_mm=args.max_depth_mm,
        queue_size=args.queue_size,
        enable_imu=not args.no_imu,
        display_fps=args.display_fps,
        playback_display_fps=args.playback_display_fps,
        telemetry_fps=args.telemetry_fps,
        enable_audio=not args.no_audio,
        audio_device_substring=args.audio_device_substring,
        audio_sample_rate=args.audio_sample_rate,
        audio_channels=args.audio_channels,
        audio_chunk_seconds=args.audio_chunk_seconds,
        auto_start=args.auto_start,
        smoke_seconds=args.seconds if args.smoke else 0.0,
        record_smoke_seconds=args.seconds if args.record_smoke else 0.0,
        playback_smoke_path=args.playback_smoke,
    )


def main() -> int:
    config = parse_args()
    if config.playback_smoke_path:
        return run_playback_smoke(config)
    if config.record_smoke_seconds:
        return run_record_smoke(config)
    if config.smoke_seconds:
        return run_smoke(config)

    root = tk.Tk()
    OakViewerApp(root, config)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
