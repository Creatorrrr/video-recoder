# OAK-D Lite Data Viewer

Python GUI for inspecting a connected Luxonis OAK-D Lite. It shows RGB, left mono, right mono, depth, disparity, IMU telemetry and a 3D IMU XYZ axes view when available, system telemetry, device metadata, and USB link speed.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python oak_d_lite_viewer.py
```

On macOS, use the launcher so the Tk window is started through a foreground Python app process:

```bash
./run_gui.sh
```

The launcher stops any existing `oak_d_lite_viewer.py` process before starting a new one. By default the window opens idle so macOS can keep the controls responsive; press `Start` to attach to the OAK-D Lite. Use `--auto-start` if you want the camera stream to start as soon as the window opens.

Useful options:

```bash
./run_gui.sh --fps 10
./run_gui.sh --display-fps 2
./run_gui.sh --playback-display-fps 10
./run_gui.sh --stereo-decimation-factor 1
./run_gui.sh --auto-start
./run_gui.sh --no-imu
./run_gui.sh --smoke --seconds 5
./run_gui.sh --record-smoke --seconds 5
./run_gui.sh --playback-smoke recordings/session_YYYYMMDD_HHMMSS_<mxid>
```

If the USB status shows `HIGH`, the camera is running over USB 2.0. Use a USB 3 capable cable and port for more bandwidth.

## Recording

Use the toolbar buttons in the live viewer:

- `Record`: start a new recording session under `recordings/`.
- `Stop Rec`: stop recording and flush the session metadata.
- `Load Session`: choose a saved session directory.
- `Play`, `Pause`, `Stop Playback`: replay a saved session through the same viewer panels.

Recording is attached to the DepthAI message path, not the rendered Tk canvas. RGB, left mono, right mono, depth, disparity, IMU packets, and system telemetry are written before display-only color maps are applied. Frame payloads are saved at each stream's actual DepthAI output resolution. The stereo node is configured with decimation factor `1` by default so depth/disparity are computed at the mono input resolution.

Session layout:

```text
recordings/
  session_YYYYMMDD_HHMMSS_<mxid>/
    metadata.json
    events.jsonl
    imu.jsonl
    system.jsonl
    streams/
      rgb/*.npy
      left/*.npy
      right/*.npy
      depth/*.npy
      disparity/*.npy
```

Each frame event records stream name, sequence number, device timestamp, host timestamp, host receive time, payload path, shape, and dtype. Depth and disparity payloads are stored as their output arrays; the colorized views are regenerated only for display and playback.

The initial implementation intentionally uses simple file-based `.jsonl` and `.npy` storage. MCAP, Zarr, and on-device video encoder output are left as future export/storage options.

## Test

Hardware-free recording/playback checks:

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m py_compile oak_d_lite_viewer.py
```

With a connected OAK-D Lite:

```bash
.venv/bin/python oak_d_lite_viewer.py --smoke --seconds 5
.venv/bin/python oak_d_lite_viewer.py --record-smoke --seconds 5
.venv/bin/python oak_d_lite_viewer.py --playback-smoke recordings/session_YYYYMMDD_HHMMSS_<mxid>
```
