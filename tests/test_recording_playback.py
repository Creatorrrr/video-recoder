import json
import queue
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import depthai as dai

from oak_d_lite_viewer import (
    PlaybackWorker,
    RecorderThread,
    RecordingSession,
    StreamSample,
    ViewerConfig,
    audio_monitor_event_from_chunk,
    audio_monitor_text,
    configure_stereo_depth,
    list_recording_sessions,
    parse_args,
    playback_event_to_gui,
    read_jsonl,
)


def make_sample(stream: str, payload: object, seq: int, metadata: dict | None = None) -> StreamSample:
    return StreamSample(
        type="frame",
        stream=stream,
        sequence_num=seq,
        ts_device_ns=seq * 100_000_000,
        ts_host_ns=seq * 100_000_000 + 1_000,
        host_received_ns=seq * 100_000_000 + 2_000,
        payload=payload,
        metadata=metadata or {},
    )


def make_audio_sample(payload: object, seq: int, metadata: dict | None = None) -> StreamSample:
    return StreamSample(
        type="audio",
        stream="respeaker_audio",
        sequence_num=seq,
        ts_device_ns=None,
        ts_host_ns=seq * 100_000_000 + 1_000,
        host_received_ns=seq * 100_000_000 + 2_000,
        payload=payload,
        metadata=metadata or {},
    )


class RecordingPlaybackTests(unittest.TestCase):
    def test_default_live_capture_and_display_fps_are_30(self) -> None:
        self.assertEqual(ViewerConfig().fps, 30.0)
        self.assertEqual(ViewerConfig().display_fps, 30.0)

        with mock.patch("sys.argv", ["oak_d_lite_viewer.py"]):
            config = parse_args()
        self.assertEqual(config.fps, 30.0)
        self.assertEqual(config.display_fps, 30.0)

    def test_audio_monitor_event_reports_chunk_levels_and_status(self) -> None:
        audio = np.array(
            [
                [0, 1000, -1000, 2000, -2000, 3000],
                [0, -1000, 1000, -2000, 2000, -3000],
            ],
            dtype=np.int16,
        )
        metadata = {
            "sample_rate": 16000,
            "channels": 6,
            "frames": 2,
            "chunk_index": 4,
            "sample_offset": 6,
            "capture_status": "",
        }

        event = audio_monitor_event_from_chunk(audio, metadata, host_received_ns=123)

        self.assertEqual(event["type"], "audio_monitor")
        self.assertEqual(event["stream"], "respeaker_audio")
        self.assertEqual(event["chunk_index"], 4)
        self.assertEqual(event["sample_offset"], 8)
        self.assertEqual(event["frames"], 2)
        self.assertEqual(event["sample_rate"], 16000)
        self.assertEqual(event["channels"], 6)
        self.assertEqual(len(event["rms"]), 6)
        self.assertEqual(event["peak"], [0, 1000, 1000, 2000, 2000, 3000])
        text = audio_monitor_text(event)
        self.assertIn("receiving", text)
        self.assertIn("chunk: 4", text)
        self.assertIn("frames: 2", text)
        self.assertIn("16000 Hz", text)
        self.assertIn("rms dBFS", text)

    def test_stereo_depth_config_keeps_native_decimation_by_default(self) -> None:
        pipeline = dai.Pipeline()
        stereo = pipeline.create(dai.node.StereoDepth)

        configure_stereo_depth(stereo, ViewerConfig())

        raw_config = stereo.initialConfig.get()
        self.assertEqual(raw_config.postProcessing.decimationFilter.decimationFactor, 1)

    def test_list_recording_sessions_returns_valid_sessions_latest_first(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            older = root / "session_older"
            newer = root / "session_newer"
            invalid = root / "session_invalid"
            for path in (older, newer, invalid):
                path.mkdir()
            for path, started, frames in (
                (older, "2026-06-24T01:00:00+00:00", 2),
                (newer, "2026-06-24T02:00:00+00:00", 5),
            ):
                (path / "metadata.json").write_text(
                    json.dumps(
                        {
                            "started_at_utc": started,
                            "status": "closed",
                            "event_count": frames + 1,
                            "frame_counts": {"rgb": frames},
                        }
                    ),
                    encoding="utf-8",
                )
                (path / "events.jsonl").write_text("{}\n", encoding="utf-8")
            (invalid / "metadata.json").write_text("{}", encoding="utf-8")

            sessions = list_recording_sessions(root)

            self.assertEqual([session.path.name for session in sessions], ["session_newer", "session_older"])
            self.assertIn("frames=5", sessions[0].label)

    def test_recording_session_preserves_raw_frame_payloads_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            depth = np.array([[0, 1000], [2000, 3000]], dtype=np.uint16)
            disparity = np.array([[1, 2], [3, 4]], dtype=np.uint8)
            rgb = np.zeros((2, 2, 3), dtype=np.uint8)
            rgb[0, 0] = [10, 20, 30]

            session = RecordingSession(
                Path(temp_dir),
                ViewerConfig(),
                {"name": "Fake OAK", "mxid": "FAKE123", "usb_label": "recorded", "imu_enabled": True, "cameras": []},
                {"eeprom": {"fake": True}},
            )
            recorder = RecorderThread(session, max_queue_size=8)
            recorder.start()
            self.assertTrue(recorder.submit(make_sample("depth", depth, 1, {"mode": "uint16_mm"})))
            self.assertTrue(recorder.submit(make_sample("disparity", disparity, 2, {"mode": "raw_disparity"})))
            self.assertTrue(recorder.submit(make_sample("rgb", rgb, 3, {"mode": "bgr"})))
            self.assertTrue(
                recorder.submit(
                    StreamSample(
                        type="imu",
                        stream="imu",
                        sequence_num=4,
                        ts_device_ns=400_000_000,
                        ts_host_ns=400_001_000,
                        host_received_ns=400_002_000,
                        payload=[
                            {
                                "packet_index": 0,
                                "accel": {"x": 1.0, "y": 2.0, "z": 3.0, "sequence_num": 10},
                                "gyro": {"x": 0.1, "y": 0.2, "z": 0.3, "sequence_num": 11},
                            },
                            {
                                "packet_index": 1,
                                "accel": {"x": 4.0, "y": 5.0, "z": 6.0, "sequence_num": 12},
                                "gyro": {"x": 0.4, "y": 0.5, "z": 0.6, "sequence_num": 13},
                            },
                        ],
                        metadata={},
                    )
                )
            )
            recorder.stop()
            recorder.join(timeout=5)
            self.assertFalse(recorder.is_alive())

            metadata = json.loads((session.path / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "closed")
            self.assertEqual(metadata["frame_counts"]["depth"], 1)
            self.assertEqual(metadata["frame_counts"]["disparity"], 1)
            self.assertEqual(metadata["frame_counts"]["rgb"], 1)
            self.assertEqual(metadata["recording"]["sync_policy"], "realtime_consumed")
            self.assertTrue(metadata["recording"]["streams_are_rate_independent"])
            self.assertEqual(metadata["recording"]["output_queue"], {"blocking": False, "max_size": 4})
            self.assertIn("recorder_queue_full", metadata["recording"]["drop_count_scope"])
            self.assertIn("DepthAI non-blocking output queue overwrites", metadata["recording"]["drop_count_scope"])
            self.assertEqual(metadata["drop_counts"]["rgb"], 0)
            self.assertEqual(metadata["stream_stats"]["depth"]["count"], 1)
            self.assertEqual(metadata["seq_gap_stats"]["depth"]["gap_events"], 0)
            self.assertEqual(metadata["calibration"]["eeprom"]["fake"], True)

            events = read_jsonl(session.path / "events.jsonl")
            frame_events = [event for event in events if event["type"] == "frame"]
            self.assertEqual(len(frame_events), 3)
            depth_event = next(event for event in frame_events if event["stream"] == "depth")
            loaded_depth = np.load(session.path / depth_event["payload_path"])
            np.testing.assert_array_equal(loaded_depth, depth)
            self.assertEqual(depth_event["dtype"], "uint16")
            self.assertEqual(depth_event["shape"], [2, 2])
            self.assertEqual(depth_event["seq"], 1)
            self.assertEqual(depth_event["ts_device_ns"], 100_000_000)

            imu_events = read_jsonl(session.path / "imu.jsonl")
            self.assertEqual(len(imu_events), 1)
            self.assertEqual(imu_events[0]["packet_count"], 2)

            gui_event = playback_event_to_gui(session.path, depth_event, max_depth_mm=8000)
            self.assertIsNotNone(gui_event)
            self.assertEqual(gui_event["type"], "frame")
            self.assertEqual(gui_event["stream"], "depth")
            self.assertEqual(gui_event["frame"].shape, (2, 2, 3))
            self.assertEqual(gui_event["seq"], 1)

    def test_recording_session_preserves_audio_chunks_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            audio = np.arange(24, dtype=np.int16).reshape(4, 6)
            audio_metadata = {
                "status": "connected",
                "name": "reSpeaker XVF3800 4-Mic Array",
                "index": 1,
                "sample_rate": 16000,
                "channels": 6,
                "channel_map": [
                    "processed_auto_select",
                    "raw_mic_0",
                    "raw_mic_2",
                    "asr_or_aec_residual_3",
                    "raw_mic_1",
                    "raw_mic_3",
                ],
            }

            session = RecordingSession(
                Path(temp_dir),
                ViewerConfig(),
                {"name": "Fake OAK", "mxid": "FAKE123", "usb_label": "recorded", "imu_enabled": True, "cameras": []},
                None,
                audio_metadata,
            )
            recorder = RecorderThread(session, max_queue_size=8)
            recorder.start()
            self.assertTrue(
                recorder.submit(
                    make_audio_sample(
                        audio,
                        1,
                        {
                            "sample_rate": 16000,
                            "channels": 6,
                            "frames": 4,
                            "chunk_index": 1,
                            "chunk_start_host_ns": 100_000_000,
                            "chunk_end_host_ns": 100_250_000,
                        },
                    )
                )
            )
            recorder.stop()
            recorder.join(timeout=5)
            self.assertFalse(recorder.is_alive())

            metadata = json.loads((session.path / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["audio"]["status"], "connected")
            self.assertEqual(metadata["audio"]["channels"], 6)
            self.assertEqual(metadata["audio_counts"]["respeaker_audio"], 1)
            self.assertEqual(metadata["audio_stats"]["respeaker_audio"]["count"], 1)
            self.assertIn("audio", metadata["storage"])

            audio_events = read_jsonl(session.path / "audio.jsonl")
            self.assertEqual(len(audio_events), 1)
            self.assertEqual(audio_events[0]["type"], "audio")
            self.assertEqual(audio_events[0]["shape"], [4, 6])
            self.assertEqual(audio_events[0]["dtype"], "int16")
            self.assertEqual(audio_events[0]["frames"], 4)
            self.assertEqual(audio_events[0]["sample_rate"], 16000)
            loaded_audio = np.load(session.path / audio_events[0]["payload_path"])
            np.testing.assert_array_equal(loaded_audio, audio)

    def test_recording_session_preserves_each_stream_output_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            rgb = np.zeros((2, 4, 3), dtype=np.uint8)
            left = np.arange(16, dtype=np.uint8).reshape(4, 4)
            depth = np.arange(4, dtype=np.uint16).reshape(2, 2)

            session = RecordingSession(
                Path(temp_dir),
                ViewerConfig(),
                {"name": "Fake OAK", "mxid": "FAKE123", "usb_label": "recorded", "imu_enabled": True, "cameras": []},
                None,
            )
            recorder = RecorderThread(session, max_queue_size=8)
            recorder.start()
            self.assertTrue(recorder.submit(make_sample("rgb", rgb, 1, {"mode": "bgr"})))
            self.assertTrue(recorder.submit(make_sample("left", left, 2, {"mode": "gray"})))
            self.assertTrue(recorder.submit(make_sample("depth", depth, 3, {"mode": "uint16_mm"})))
            recorder.stop()
            recorder.join(timeout=5)
            self.assertFalse(recorder.is_alive())

            metadata = json.loads((session.path / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["recording"]["shape_policy"], "preserve_stream_output_shape")

            events = [event for event in read_jsonl(session.path / "events.jsonl") if event["type"] == "frame"]
            self.assertEqual(len(events), 3)
            rgb_event = next(event for event in events if event["stream"] == "rgb")
            left_event = next(event for event in events if event["stream"] == "left")
            depth_event = next(event for event in events if event["stream"] == "depth")
            self.assertEqual(rgb_event["shape"], [2, 4, 3])
            self.assertEqual(left_event["shape"], [4, 4])
            self.assertEqual(depth_event["shape"], [2, 2])
            np.testing.assert_array_equal(np.load(session.path / rgb_event["payload_path"]), rgb)
            np.testing.assert_array_equal(np.load(session.path / left_event["payload_path"]), left)
            np.testing.assert_array_equal(np.load(session.path / depth_event["payload_path"]), depth)

    def test_recording_metadata_reports_stream_rate_and_sequence_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            rgb = np.zeros((2, 2, 3), dtype=np.uint8)
            depth = np.ones((2, 2), dtype=np.uint16)

            session = RecordingSession(
                Path(temp_dir),
                ViewerConfig(queue_size=3),
                {"name": "Fake OAK", "mxid": "FAKE123", "usb_label": "recorded", "imu_enabled": True, "cameras": []},
                None,
            )
            recorder = RecorderThread(session, max_queue_size=8)
            recorder.start()
            self.assertTrue(recorder.submit(make_sample("rgb", rgb, 1, {"mode": "bgr"})))
            self.assertTrue(recorder.submit(make_sample("rgb", rgb, 3, {"mode": "bgr"})))
            self.assertTrue(recorder.submit(make_sample("depth", depth, 10, {"mode": "uint16_mm"})))
            recorder.stop()
            recorder.join(timeout=5)
            self.assertFalse(recorder.is_alive())

            metadata = json.loads((session.path / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["schema_version"], 4)
            self.assertEqual(metadata["recording"]["sync_policy"], "realtime_consumed")
            self.assertEqual(metadata["recording"]["output_queue"], {"blocking": False, "max_size": 3})

            rgb_stats = metadata["stream_stats"]["rgb"]
            self.assertEqual(rgb_stats["count"], 2)
            self.assertEqual(rgb_stats["timestamp_count"], 2)
            self.assertAlmostEqual(rgb_stats["duration_s"], 0.2)
            self.assertAlmostEqual(rgb_stats["effective_fps"], 5.0)
            self.assertAlmostEqual(rgb_stats["median_dt_ms"], 200.0)
            self.assertAlmostEqual(rgb_stats["p95_dt_ms"], 200.0)

            rgb_seq_gaps = metadata["seq_gap_stats"]["rgb"]
            self.assertEqual(rgb_seq_gaps["count"], 2)
            self.assertEqual(rgb_seq_gaps["first_seq"], 1)
            self.assertEqual(rgb_seq_gaps["last_seq"], 3)
            self.assertEqual(rgb_seq_gaps["gap_events"], 1)
            self.assertEqual(rgb_seq_gaps["missing_sequences"], 1)
            self.assertEqual(rgb_seq_gaps["max_gap"], 2)

            depth_stats = metadata["stream_stats"]["depth"]
            self.assertEqual(depth_stats["count"], 1)
            self.assertIsNone(depth_stats["effective_fps"])

    def test_playback_worker_replays_saved_session_events(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            session = RecordingSession(
                Path(temp_dir),
                ViewerConfig(),
                {"name": "Fake OAK", "mxid": "FAKE123", "usb_label": "recorded", "imu_enabled": True, "cameras": []},
                None,
            )
            recorder = RecorderThread(session)
            recorder.start()
            recorder.submit(make_sample("left", np.ones((2, 2), dtype=np.uint8), 1, {"mode": "gray"}))
            recorder.submit(make_sample("right", np.full((2, 2), 2, dtype=np.uint8), 2, {"mode": "gray"}))
            recorder.stop()
            recorder.join(timeout=5)

            events = __import__("queue").Queue()
            worker = PlaybackWorker(session.path, events, max_depth_mm=8000, speed=1000.0)
            worker.start()
            worker.join(timeout=5)
            self.assertFalse(worker.is_alive())

            emitted = []
            while not events.empty():
                emitted.append(events.get_nowait())
            self.assertTrue(any(event.get("type") == "metadata" for event in emitted))
            self.assertEqual(len([event for event in emitted if event.get("type") == "frame"]), 2)
            self.assertTrue(any(event.get("state") == "done" for event in emitted))

    def test_playback_worker_plays_saved_audio_chunks(self) -> None:
        class FakeAudioSink:
            def __init__(self) -> None:
                self.started: list[dict] = []
                self.writes: list[tuple[np.ndarray, dict]] = []
                self.stopped = False

            def start(self, metadata: dict) -> None:
                self.started.append(metadata)

            def write(self, audio: np.ndarray, record: dict) -> None:
                self.writes.append((audio.copy(), dict(record)))

            def stop(self) -> None:
                self.stopped = True

        with tempfile.TemporaryDirectory() as temp_dir:
            audio = np.arange(24, dtype=np.int16).reshape(4, 6)
            audio_metadata = {
                "status": "connected",
                "name": "reSpeaker XVF3800 4-Mic Array",
                "index": 1,
                "sample_rate": 16000,
                "channels": 6,
                "channel_map": [
                    "processed_auto_select",
                    "raw_mic_0",
                    "raw_mic_2",
                    "asr_or_aec_residual_3",
                    "raw_mic_1",
                    "raw_mic_3",
                ],
            }
            session = RecordingSession(
                Path(temp_dir),
                ViewerConfig(),
                {"name": "Fake OAK", "mxid": "FAKE123", "usb_label": "recorded", "imu_enabled": True, "cameras": []},
                None,
                audio_metadata,
            )
            recorder = RecorderThread(session)
            recorder.start()
            recorder.submit(
                make_audio_sample(
                    audio,
                    1,
                    {
                        "sample_rate": 16000,
                        "channels": 6,
                        "frames": 4,
                        "chunk_index": 1,
                        "sample_offset": 0,
                        "chunk_start_host_ns": 100_000_000,
                        "chunk_end_host_ns": 100_250_000,
                    },
                )
            )
            recorder.stop()
            recorder.join(timeout=5)

            sink = FakeAudioSink()
            emitted: queue.Queue[dict] = queue.Queue()
            worker = PlaybackWorker(
                session.path,
                emitted,
                max_depth_mm=8000,
                speed=1000.0,
                play_audio=True,
                audio_sink_factory=lambda _events: sink,
            )
            worker.start()
            worker.join(timeout=5)
            self.assertFalse(worker.is_alive())

            self.assertEqual(len(sink.started), 1)
            self.assertTrue(sink.stopped)
            self.assertEqual(len(sink.writes), 1)
            np.testing.assert_array_equal(sink.writes[0][0], audio)
            self.assertEqual(sink.writes[0][1]["type"], "audio")

            events = []
            while not emitted.empty():
                events.append(emitted.get_nowait())
            audio_monitor_events = [event for event in events if event.get("type") == "audio_monitor"]
            self.assertEqual(len(audio_monitor_events), 1)
            self.assertEqual(audio_monitor_events[0]["chunk_index"], 1)
            self.assertIn("playback", audio_monitor_events[0]["text"])
            self.assertTrue(any(event.get("state") == "done" for event in events))

    def test_playback_uses_host_received_timestamps_for_mixed_clock_events(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            session_path = Path(temp_dir) / "session_mixed_clock"
            session_path.mkdir()
            (session_path / "metadata.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "device": {"name": "Fake OAK", "mxid": "FAKE123", "usb_label": "recorded", "imu_enabled": True},
                    }
                ),
                encoding="utf-8",
            )
            events = [
                {
                    "type": "imu",
                    "stream": "imu",
                    "ts_device_ns": 1_000_000_000,
                    "host_received_ns": 10_000_000_000,
                    "records": [],
                },
                {
                    "type": "system",
                    "stream": "system",
                    "ts_device_ns": 1_000_000_000_000_000,
                    "host_received_ns": 10_010_000_000,
                    "readings": {"chip_temp_avg_c": 42.0},
                },
                {
                    "type": "imu",
                    "stream": "imu",
                    "ts_device_ns": 1_020_000_000,
                    "host_received_ns": 10_020_000_000,
                    "records": [],
                },
            ]
            (session_path / "events.jsonl").write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )

            emitted: queue.Queue[dict] = queue.Queue()
            worker = PlaybackWorker(session_path, emitted, max_depth_mm=8000, speed=1.0)
            worker.start()
            worker.join(timeout=1)
            self.assertFalse(worker.is_alive())

            states = []
            while not emitted.empty():
                event = emitted.get_nowait()
                if event.get("type") == "state":
                    states.append(event.get("state"))
            self.assertIn("done", states)


if __name__ == "__main__":
    unittest.main()
