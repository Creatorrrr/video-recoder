# OAK-D Lite Data Viewer

Python Tk GUI for inspecting and recording the main data streams from a Luxonis OAK-D Lite. It displays RGB, left mono, right mono, depth, disparity, raw IMU telemetry with a 3D axes view, system telemetry, device metadata, camera metadata, USB link speed, and optional reSpeaker XVF3800 microphone-array status.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Tk is provided by the system Python installation on most macOS setups. The live viewer requires a connected OAK-D Lite; playback smoke tests can run from an existing saved session.

## Run

```bash
.venv/bin/python oak_d_lite_viewer.py
```

On macOS, prefer the launcher so the Tk window is started through a foreground Python app process:

```bash
./run_gui.sh
```

The launcher stops any existing `oak_d_lite_viewer.py` process before starting a new one unless `OAK_VIEWER_KEEP_EXISTING=1` is set. By default the window opens idle; press `Start` to attach to the OAK-D Lite. Use `--auto-start` to connect as soon as the window opens.

## Options

Useful examples:

```bash
./run_gui.sh --fps 30
./run_gui.sh --rgb-width 640 --rgb-height 360
./run_gui.sh --display-fps 30
./run_gui.sh --playback-display-fps 10
./run_gui.sh --telemetry-fps 4
./run_gui.sh --stereo-decimation-factor 1
./run_gui.sh --max-depth-mm 8000
./run_gui.sh --queue-size 4
./run_gui.sh --auto-start
./run_gui.sh --no-imu
./run_gui.sh --no-audio
./run_gui.sh --audio-chunk-seconds 0.25
./run_gui.sh --smoke --seconds 5
./run_gui.sh --record-smoke --seconds 5
./run_gui.sh --playback-smoke recordings/session_YYYYMMDD_HHMMSS_<mxid>
```

Current defaults:

| Option | Default | Notes |
| --- | ---: | --- |
| `--fps` | `30.0` | DepthAI camera pipeline FPS for RGB and mono cameras. |
| `--rgb-width` / `--rgb-height` | `640` / `360` | RGB preview output size. Values must be positive. |
| `--display-fps` | `30.0` | Live GUI render throttle per image stream. |
| `--playback-display-fps` | `10.0` | Playback GUI render throttle per image stream. |
| `--telemetry-fps` | `4.0` | IMU text and axes update throttle. |
| `--stereo-decimation-factor` | `1` | StereoDepth decimation factor. Allowed range is `1` to `4`. |
| `--max-depth-mm` | `8000` | Upper bound used when colorizing depth for display and playback. |
| `--queue-size` | `4` | DepthAI output queue size. |
| `--auto-start` | off | Start live streaming automatically when the window opens. |
| `--no-imu` | off | Skip the IMU node. If IMU startup fails, the app retries without IMU. |
| `--no-audio` | off | Disable optional microphone-array capture and playback audio output. |
| `--audio-device-substring` | `reSpeaker XVF3800` | Input-device name match used for microphone-array detection. |
| `--audio-sample-rate` | `16000` | Requested microphone-array sample rate. |
| `--audio-channels` | `0` | Requested microphone-array channel count; `0` records all exposed input channels. |
| `--audio-chunk-seconds` | `0.5` | Audio chunk duration written per payload file. |
| `--smoke --seconds N` | `5.0` | Hardware smoke test for live streaming. |
| `--record-smoke --seconds N` | `5.0` | Hardware smoke test that records a short session. |
| `--playback-smoke PATH` | none | Hardware-free playback smoke test for a saved session. |

If the USB status shows `HIGH`, the camera is running over USB 2.0. Use a USB 3 capable cable and port for more bandwidth. `SUPER` and `SUPER_PLUS` indicate USB 3.x class links.

## GUI

Toolbar controls:

- `Start`: connect to the OAK-D Lite and begin live streaming.
- `Stop`: stop the active live worker and flush any active recorder.
- `Record`: start a new recording session under `recordings/`; if live streaming is not active, this starts it first.
- `Stop Rec`: stop recording and rewrite final session metadata.
- `Load Session`: open a picker for saved `recordings/session_*` directories.
- `Play`, `Pause`, `Stop Playback`: replay a saved session through the same viewer panels.

The status bar shows microphone-array connection state. The right-side `Mic Array` panel shows the detected channel map while idle and switches to live receive monitoring during recording or audio playback, including chunk count, frames, sample offset, sample rate, per-channel RMS dBFS, peak levels, and capture/playback status.

Keyboard shortcuts:

- `Control-r`: start recording.
- `Control-e`: stop recording.
- `Control-o`: load a session.
- `Control-p`: play or resume playback.
- `Escape`: stop playback.

## Recording

Recording is attached to the DepthAI message path, not the rendered Tk canvas. While recording, RGB, left mono, right mono, depth, disparity, IMU packets, and system telemetry are written before display-only color maps are applied. If a matching microphone array is connected, audio chunks are recorded at the same time using host monotonic timestamps. Frame payloads are saved at each stream's actual DepthAI output resolution. The stereo node uses decimation factor `1` by default so depth and disparity are computed at the mono input resolution.

The recording policy is `realtime_consumed`: each stream is saved when the live app receives a DepthAI packet for that stream. Streams are rate-independent and asynchronous, so RGB and depth are not guaranteed to have the same FPS, count, sequence numbers, or one-to-one frame pairing. DepthAI output queues are opened with `blocking=False` and `maxSize` from `--queue-size`; packets overwritten inside those non-blocking queues before the app calls `tryGet()` are not counted as recorder drops.

Session layout:

```text
recordings/
  session_YYYYMMDD_HHMMSS_<mxid>/
    metadata.json
    events.jsonl
    imu.jsonl
    system.jsonl
    audio.jsonl
    streams/
      rgb/*.npy
      left/*.npy
      right/*.npy
      depth/*.npy
      disparity/*.npy
      respeaker_audio/*.npy
```

`metadata.json` includes the schema version, viewer config, DepthAI version, device metadata, microphone-array metadata, calibration metadata when available, recording policy, output queue policy, frame counts, audio chunk counts, recorder drop counts, stream timing stats, sequence gap stats, event count, and storage layout. `drop_counts` only covers the recorder's own `recorder_queue_full` and `write_error` events; it does not measure DepthAI queue overwrites. `events.jsonl` is the replay timeline. `imu.jsonl`, `system.jsonl`, and `audio.jsonl` duplicate those telemetry/audio events for easier inspection.

Each frame event records stream name, sequence number, device timestamp, host timestamp, host receive time, payload path, shape, dtype, and stream metadata. Each audio event records chunk index, host timestamp range, sample offset, sample rate, channel count, shape, dtype, and payload path. Live audio receive monitoring is display-only and derived from the same audio chunks. Depth and disparity payloads are stored as raw output arrays; colorized views are regenerated only for display and playback.

The storage format is intentionally simple file-based `.jsonl` plus `.npy`. MCAP, Zarr, and on-device video encoder output are future export/storage options.

## Playback

Saved sessions can be selected from the GUI with `Load Session`. The picker lists valid sessions latest-first using `metadata.json` and ignores directories missing usable metadata. Playback uses `events.jsonl` as the timeline and replays frame, IMU, system, and audio events through the same panels as the live viewer.

If a saved session contains `audio` events, `Play` also sends the recorded chunks to the default output device through `sounddevice`. Multi-channel microphone-array payloads remain stored unchanged; for ordinary 1- or 2-channel speaker output, playback converts the recorded payload to a compatible output layout and duplicates the first processed/listenable channel for 6-channel reSpeaker recordings. Use `--no-audio` to skip audio output while still replaying the visual/telemetry streams. The `Mic Array` panel shows playback chunk levels while a saved session is playing. If `sounddevice` or a usable output device is unavailable, video playback continues and the GUI reports a warning.

Playback timing prefers `host_received_ns`, then `ts_host_ns`, then `ts_device_ns` when older or mixed-clock sessions are loaded. `--playback-smoke` runs playback without opening the GUI and uses accelerated timing for validation.

## Test

Hardware-free checks:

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
