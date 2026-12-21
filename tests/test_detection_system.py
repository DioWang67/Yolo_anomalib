"""Integration tests for DetectionSystem.

Heavy dependencies (cv2, torch, ultralytics, anomalib) are mocked via
pytest fixtures to avoid importing real GPU libraries in CI.  All mocks
are scoped to this module and cleaned up automatically so they do NOT
pollute other test files.
"""

import os
import sys
import time
import unittest
from unittest.mock import MagicMock, patch

import pytest

# Ensure project root is in path
sys.path.append(os.getcwd())

# ---------------------------------------------------------------------------
# Module-scoped autouse fixture: install mocks BEFORE any test in this file
# runs, and restore originals after ALL tests in this file finish.
# ---------------------------------------------------------------------------
_MOCKED_MODULES = [
    "cv2",
    "torch", "torch.cuda", "torch.cuda.amp",
    "ultralytics", "ultralytics.utils", "ultralytics.utils.plotting",
    "anomalib", "anomalib.config", "anomalib.data", "anomalib.engine",
    "MVS_camera_control",
]


@pytest.fixture(autouse=True, scope="module")
def _mock_heavy_deps():
    """Temporarily replace heavy native modules with MagicMock objects."""
    originals = {k: sys.modules.get(k) for k in _MOCKED_MODULES}

    mock_torch = MagicMock()
    mock_torch.__path__ = []
    mock_torch.cuda = MagicMock()
    mock_torch.cuda.amp = MagicMock()

    mock_ultralytics = MagicMock()
    mock_ultralytics.__path__ = []

    sys.modules["cv2"] = MagicMock()
    sys.modules["torch"] = mock_torch
    sys.modules["torch.cuda"] = mock_torch.cuda
    sys.modules["torch.cuda.amp"] = mock_torch.cuda.amp
    sys.modules["ultralytics"] = mock_ultralytics
    sys.modules["ultralytics.utils"] = MagicMock()
    sys.modules["ultralytics.utils.plotting"] = MagicMock()
    sys.modules["anomalib"] = MagicMock()
    sys.modules["anomalib.config"] = MagicMock()
    sys.modules["anomalib.data"] = MagicMock()
    sys.modules["anomalib.engine"] = MagicMock()
    sys.modules["MVS_camera_control"] = MagicMock()

    yield  # ── tests run here ──

    # Restore originals
    for key, original in originals.items():
        if original is None:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = original


# Import AFTER the fixture installs mocks (pytest evaluates fixtures before
# test collection within the module when using autouse + module scope).
# We use a lazy import helper so the real import happens inside each test.
_DetectionSystem = None


def _get_detection_system():
    global _DetectionSystem
    if _DetectionSystem is None:
        from core.detection_system import DetectionSystem
        _DetectionSystem = DetectionSystem
    return _DetectionSystem


class _InFlightCamera:
    """A free-running camera: frames already exposing when a setting changes
    still arrive afterwards, and an SDK buffer clear does not reach them."""

    is_initialized = True

    def __init__(self, *, exposure: float, in_flight: int) -> None:
        self.exposure = exposure
        self.in_flight = in_flight
        self._in_flight: list[float] = []

    def set_exposure(self, value: float) -> bool:
        if value != self.exposure:
            self._in_flight = [self.exposure] * self.in_flight
        self.exposure = value
        return True

    def set_gain(self, value: float) -> bool:
        return True

    def clear_image_buffer(self) -> bool:
        return True  # drops queued frames; the in-flight ones come after it

    def capture_frame(self, timeout_ms=None):
        return [self.capture_frame_exposure()]

    def capture_frame_exposure(self) -> float:
        return self._in_flight.pop(0) if self._in_flight else self.exposure


class TestDetectionSystemIntegration(unittest.TestCase):
    def setUp(self):
        DetectionSystem = _get_detection_system()
        with patch("core.detection_system.DetectionConfig.from_yaml") as mock_cfg:
            mock_cfg.return_value = MagicMock(
                output_dir="Result",
                max_cache_size=5,
                buffer_limit=10,
            )
            # initialize_camera=False: the camera is replaced by a mock on the
            # next line. Letting the constructor connect first sent every test
            # here through the real camera SDK; on the station PC that meant
            # opening the station camera before the mock replaced it.
            self.system = DetectionSystem(config_path=None, initialize_camera=False)
            self.system.camera = MagicMock()
            self.system.camera.capture_frame.return_value = MagicMock()

    def tearDown(self):
        import time
        try:
            if self.system.pipeline_running:
                self.system.stop_pipeline(timeout=2.0)
        except Exception:
            pass
        try:
            self.system.shutdown()
        except Exception:
            pass
        # Allow daemon threads from AsyncPipelineManager to fully terminate
        time.sleep(0.3)

    def test_pipeline_lifecycle(self):
        """Verify that start_pipeline and stop_pipeline orchestrate workers correctly."""
        self.system.load_model_configs = MagicMock()
        self.system._prepare_resources = MagicMock()
        self.system.run_inference = MagicMock(
            return_value={"status": "PASS", "detections": []}
        )
        self.system.finalize_detection = MagicMock()
        self.system.persist_detection = MagicMock()

        self.system.start_pipeline("LED", "A", "yolo")
        self.assertTrue(self.system.pipeline_running)

        mgr = self.system._pipeline
        self.assertIsNotNone(mgr._acq_worker)
        self.assertIsNotNone(mgr._inf_worker)
        self.assertIsNotNone(mgr._sto_worker)
        self.assertTrue(mgr._acq_worker.is_alive())

        # ``stop()`` is a *bounded* stop by design: it keeps ownership and warns
        # rather than blocking forever when a worker misses its budget, and
        # ``running`` then auto-resets once the worker actually finishes. The
        # acquisition worker here spins on a mock camera with no capture
        # interval, so under coverage instrumentation on a shared runner it can
        # still be inside a loop when the budget expires — this assertion raced
        # that and flaked on CI while passing locally and on the uninstrumented
        # jobs. Poll the documented end state instead of sampling it once; a
        # pipeline that genuinely fails to stop still fails this test.
        self.system.stop_pipeline(timeout=10.0)
        deadline = time.monotonic() + 10.0
        while self.system.pipeline_running and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(self.system.pipeline_running)

    def test_shutdown_cleanup(self):
        """Verify that shutdown() calls stop_pipeline() when pipeline is running."""
        self.system.stop_pipeline = MagicMock()
        self.system._pipeline._active = True
        self.system.shutdown()
        self.system.stop_pipeline.assert_called_once()

    def test_pipeline_stats(self):
        """Verify stats reporting."""
        self.system.load_model_configs = MagicMock()
        self.system._prepare_resources = MagicMock()
        self.system.run_inference = MagicMock(
            return_value={"status": "PASS", "detections": []}
        )
        self.system.start_pipeline("LED", "A", "yolo")
        stats = self.system.pipeline_stats()
        self.assertEqual(stats["pipeline_running"], True)
        self.assertIn("frames_captured", stats)
        self.system.stop_pipeline()

    def test_run_inference_delegates_fusion_runner(self):
        """Verify fusion inference is delegated to the extracted runner."""
        expected_result = {"status": "PASS", "detections": []}
        runner_instance = MagicMock()
        runner_instance.run.return_value = expected_result

        with patch("core.detection_system.FusionInferenceRunner") as runner_cls:
            runner_cls.return_value = runner_instance

            result = self.system.run_inference(
                MagicMock(), "LED", "A", "fusion", MagicMock()
            )

        self.assertEqual(result, expected_result)
        runner_cls.assert_called_once_with(
            self.system.model_manager, self.system.config, self.system.result_sink
        )
        runner_instance.run.assert_called_once()
        adjust_callback = runner_instance.run.call_args.kwargs[
            "adjust_anomalib_output_path"
        ]
        self.assertIs(adjust_callback.__self__, self.system)
        self.assertIs(
            adjust_callback.__func__,
            self.system._adjust_anomalib_output_path.__func__,
        )

    def test_prepare_resources_loads_color_overrides_before_color_checker(self):
        """Verify DetectionSystem wires model-level color overrides into color checker."""
        self.system.load_model_configs = MagicMock()
        self.system.config.enable_color_check = True
        self.system.config.color_model_path = "models/color.pkl"
        self.system.config.color_checker_type = "color_qc"
        self.system.config.color_score_threshold = 0.7
        self.system.color_override_loader = MagicMock()
        self.system.color_override_loader.load.return_value = (
            {"red": 0.91},
            {"red": {"min_area": 3}},
            {"yellow_h_min": 18},
        )
        self.system.color_service = MagicMock()
        run_logger = MagicMock()

        self.system._prepare_resources("LED", "A", "yolo", run_logger)

        self.system.color_override_loader.load.assert_called_once_with(
            self.system.config,
            "LED",
            "A",
            "yolo",
            self.system.logger.logger,
        )
        self.system.color_service.ensure_loaded.assert_called_once_with(
            "models/color.pkl",
            overrides={"red": 0.91},
            rules_overrides={"red": {"min_area": 3}},
            checker_type="color_qc",
            default_threshold=0.7,
            decision_tuning={"yellow_h_min": 18},
            algorithm_enforcement=(
                self.system.config.color_baseline_algorithm_enforcement
            ),
        )

    def test_apply_camera_settings_pushes_exposure_and_gain_once(self):
        """Per-model exposure/gain applied on change, skipped when unchanged."""
        self.system.camera = MagicMock()
        self.system.camera.is_initialized = True
        self.system.config.exposure_time = "51170.0000"
        self.system.config.gain = "23.0"

        self.system._apply_camera_settings_from_config()
        self.system.camera.set_exposure.assert_called_once_with(51170.0)
        self.system.camera.set_gain.assert_called_once_with(23.0)

        # Same values again -> no redundant hardware calls (hot-path guard)
        self.system._apply_camera_settings_from_config()
        self.system.camera.set_exposure.assert_called_once()
        self.system.camera.set_gain.assert_called_once()

        # Changed exposure -> re-applied
        self.system.config.exposure_time = "42000.0000"
        self.system._apply_camera_settings_from_config()
        self.assertEqual(self.system.camera.set_exposure.call_count, 2)

    # --- session-local exposure, under uncontrolled light ------------------
    # Cable1/A is lit by daylight plus room fluorescents: the exposure that is
    # right at 15:30 is 9.2% wrong by 16:02. A session auto-calibration
    # re-derives it and holds it here rather than in config.yaml, which keeps
    # its meaning as the last exposure a person deliberately chose.

    def _camera_at(self, exposure, gain="23.0"):
        self.system.camera = MagicMock()
        self.system.camera.is_initialized = True
        self.system.config.exposure_time = exposure
        self.system.config.gain = gain

    def test_runtime_exposure_outlives_the_model_load_before_every_inspection(self):
        """The whole point: load_model_configs must not undo the calibration.

        It re-reads the station config from disk and re-pushes exposure, and
        it runs before every inspection -- so an exposure held anywhere it
        does not consult is wiped by the operator's first press of Start.
        """
        self._camera_at("20134.0000")
        self.system._switch_model_component = MagicMock(
            return_value=(None, self.system.config)
        )
        self.system._refresh_result_sink = MagicMock()

        self.system.set_runtime_exposure_override(("Cable1", "A", "yolo"), 21980.0)
        self.system.load_model_configs("Cable1", "A", "yolo")

        self.assertEqual(self.system.camera.set_exposure.call_args[0][0], 21980.0)

    def test_a_session_exposure_does_not_follow_the_operator_to_another_station(self):
        self._camera_at("20134.0000")
        self.system._switch_model_component = MagicMock(
            return_value=(None, self.system.config)
        )
        self.system._refresh_result_sink = MagicMock()

        self.system.set_runtime_exposure_override(("Cable1", "A", "yolo"), 21980.0)
        self.system.load_model_configs("PCBA1", "A", "yolo")

        self.assertIsNone(self.system.runtime_exposure_override())
        self.assertEqual(self.system.camera.set_exposure.call_args[0][0], 20134.0)

    def test_fusion_and_yolo_name_the_same_station(self):
        self.system.set_runtime_exposure_override(("Cable1", "A", "fusion"), 21980.0)
        self.system._active_scope = ("Cable1", "A", "yolo")

        self.assertEqual(self.system.runtime_exposure_override(), 21980.0)

    def test_recording_a_session_exposure_makes_the_next_apply_push_it(self):
        """The cache is fed the effective value, never relied on to hide one."""
        self._camera_at("20134.0000")
        self.system._apply_camera_settings_from_config()
        self.assertEqual(self.system.camera.set_exposure.call_count, 1)

        self.system.set_runtime_exposure_override(("Cable1", "A", "yolo"), 21980.0)
        self.system._active_scope = ("Cable1", "A", "yolo")
        self.system._apply_camera_settings_from_config()

        self.assertEqual(self.system.camera.set_exposure.call_count, 2)
        self.assertEqual(self.system.camera.set_exposure.call_args[0][0], 21980.0)

    def test_clearing_a_session_exposure_goes_back_to_the_config(self):
        self._camera_at("20134.0000")
        self.system.set_runtime_exposure_override(("Cable1", "A", "yolo"), 21980.0)
        self.system._active_scope = ("Cable1", "A", "yolo")

        self.system.clear_runtime_exposure_override()
        self.system._apply_camera_settings_from_config()

        self.assertIsNone(self.system.runtime_exposure_override())
        self.assertEqual(self.system.camera.set_exposure.call_args[0][0], 20134.0)

    def test_disconnecting_the_camera_drops_the_session_exposure(self):
        self.system.set_runtime_exposure_override(("Cable1", "A", "yolo"), 21980.0)
        self.system.camera = MagicMock()

        self.system.disconnect_camera()

        self.assertIsNone(self.system._runtime_exposure_override)
        self.assertIsNone(self.system._applied_camera_settings)

    def test_a_human_calibration_outranks_the_sessions_guess(self):
        """reload_model_settings is what the calibration dialog calls on save."""
        self.system.set_runtime_exposure_override(("Cable1", "A", "yolo"), 21980.0)

        self.system.reload_model_settings("Cable1", "A", "yolo")

        self.assertIsNone(self.system._runtime_exposure_override)

    def test_the_effective_settings_report_only_what_the_config_lacks(self):
        self.assertEqual(self.system.effective_camera_settings(), {})

        self.system.set_runtime_exposure_override(("Cable1", "A", "yolo"), 21980.0)
        self.system._active_scope = ("Cable1", "A", "yolo")

        self.assertEqual(
            self.system.effective_camera_settings(), {"exposure_time": 21980.0}
        )

    def test_prepare_auto_inspection_settles_camera_before_preview_frames(self):
        """Auto preview must start only after per-model camera settings are ready."""
        self.system.load_model_configs = MagicMock()
        self.system._validate_runtime_for_current_model = MagicMock()
        self.system._prepare_resources = MagicMock()
        self.system._ensure_camera_settings_ready_for_capture = MagicMock()

        self.system.prepare_auto_inspection("Cable1", "A", "yolo")

        self.system.load_model_configs.assert_called_once_with("Cable1", "A", "yolo")
        self.system._validate_runtime_for_current_model.assert_called_once()
        self.system._prepare_resources.assert_called_once()
        self.assertFalse(self.system._prepare_resources.call_args.kwargs["load_model_config"])
        self.system._ensure_camera_settings_ready_for_capture.assert_called_once()

    def test_apply_camera_settings_noop_when_camera_uninitialized(self):
        self.system.camera = MagicMock()
        self.system.camera.is_initialized = False
        self.system.config.exposure_time = "1000"
        self.system.config.gain = "1.0"

        self.system._apply_camera_settings_from_config()
        self.system.camera.set_exposure.assert_not_called()
        self.system.camera.set_gain.assert_not_called()

    def test_apply_camera_settings_retries_after_hardware_rejection(self):
        """A transient hardware rejection is retried before acquisition starts."""
        self.system.camera = MagicMock()
        self.system.camera.is_initialized = True
        self.system.camera.set_exposure.side_effect = [False, True]
        self.system.camera.set_gain.return_value = True
        self.system.config.exposure_time = "22380.0000"
        self.system.config.gain = "23.0"

        with patch("core.detection_system.time.sleep"):
            self.system._apply_camera_settings_from_config()

        self.assertEqual(self.system.camera.set_exposure.call_count, 2)
        self.assertEqual(self.system.camera.set_gain.call_count, 2)
        self.assertEqual(
            self.system._applied_camera_settings,
            ("22380.0000", "23.0"),
        )

    def test_camera_settings_discard_stale_frames_before_first_inspection(self):
        """Frames queued before a model exposure update must not reach inference."""
        self.system.camera = MagicMock()
        self.system.camera.is_initialized = True
        self.system.camera.set_exposure.return_value = True
        self.system.camera.set_gain.return_value = True
        self.system.camera.clear_image_buffer.return_value = True
        self.system.config.exposure_time = "22380.0000"
        self.system.config.gain = "23.0"

        with patch("core.detection_system.time.sleep"):
            self.system._ensure_camera_settings_ready_for_capture()

        self.system.camera.set_exposure.assert_called_once_with(22380.0)
        self.system.camera.set_gain.assert_called_once_with(23.0)
        self.system.camera.clear_image_buffer.assert_called_once()
        # A successful clear is not enough: frames in flight arrive after it
        # (see test_first_frame_after_an_exposure_change_is_at_the_new_exposure).
        self.assertEqual(
            self.system.camera.capture_frame.call_count,
            self.system._CAMERA_SETTINGS_SETTLE_FRAMES,
        )
        self.assertFalse(self.system._camera_settings_need_settle)

    def test_first_frame_after_an_exposure_change_is_at_the_new_exposure(self):
        """Measured on the station 2026-12-18 (51170 <-> 21453 us, 12 switches):
        after the settle's sleep and a buffer clear that succeeded, the next
        frame was still at the old exposure 12 times out of 12, the one after
        it 11 times. The camera free-runs, so frames already exposing when the
        value changed arrive after the clear, and the first inspection after a
        product switch was judged on the previous product's exposure."""
        camera = _InFlightCamera(exposure=51170.0, in_flight=2)
        self.system.camera = camera
        self.system.config.exposure_time = "21453.0000"
        self.system.config.gain = "23.0"

        with patch("core.detection_system.time.sleep"):
            self.system._ensure_camera_settings_ready_for_capture()

        self.assertEqual(camera.capture_frame_exposure(), 21453.0)

    def test_camera_settings_continue_when_transition_frames_are_unavailable(self):
        """An empty transition buffer must not abort an otherwise retryable inspection."""
        self.system.camera = MagicMock()
        self.system.camera.is_initialized = True
        self.system.camera.set_exposure.return_value = True
        self.system.camera.set_gain.return_value = True
        self.system.camera.clear_image_buffer.return_value = False
        self.system.camera.capture_frame.return_value = None
        self.system.config.exposure_time = "22380.0000"
        self.system.config.gain = "23.0"

        with patch("core.detection_system.time.sleep"):
            self.system._ensure_camera_settings_ready_for_capture()

        self.assertEqual(
            self.system.camera.capture_frame.call_count,
            self.system._CAMERA_SETTINGS_SETTLE_FRAMES,
        )
        self.assertFalse(self.system._camera_settings_need_settle)

    def test_resolve_output_dir_rejects_project_escape(self):
        from core.security import SecurityError

        self.system.config.output_dir = ".."

        with self.assertRaises(SecurityError):
            self.system._resolve_output_dir()

    def test_refresh_result_sink_updates_config_when_output_dir_unchanged(self):
        """Model config switches must update the existing result sink."""
        sink = MagicMock()
        self.system.result_sink = sink
        self.system._sink_base_dir = self.system._resolve_output_dir()
        active_config = MagicMock(
            output_dir=str(self.system._sink_base_dir),
            buffer_limit=10,
        )
        self.system.config = active_config

        self.system._refresh_result_sink()

        sink.update_config.assert_called_once_with(active_config)

    def test_info_panel_choice_survives_a_model_config_switch(self):
        """A switch rebuilds the config; an engineer's display choice must not
        be silently reset by it."""
        sink = MagicMock()
        self.system.result_sink = sink
        self.system._sink_base_dir = self.system._resolve_output_dir()

        self.system.set_info_panel_visible(False)
        self.assertFalse(self.system.config.annotate_info_panel)

        # ``load_model_configs`` replaces the active config wholesale with one
        # merged from the pristine base config, which carries the default.
        self.system.config = MagicMock(
            output_dir=str(self.system._sink_base_dir),
            annotate_info_panel=True,
        )
        self.system._refresh_result_sink()

        self.assertFalse(self.system.config.annotate_info_panel)
        self.assertIs(sink.update_config.call_args[0][0], self.system.config)

    def test_untouched_info_panel_setting_leaves_the_config_alone(self):
        """Without an engineer's choice the config files stay authoritative."""
        self.system.result_sink = MagicMock()
        self.system._sink_base_dir = self.system._resolve_output_dir()
        self.system.config = MagicMock(
            output_dir=str(self.system._sink_base_dir),
            annotate_info_panel=False,
        )

        self.system._refresh_result_sink()

        self.assertFalse(self.system.config.annotate_info_panel)


if __name__ == "__main__":
    unittest.main()
