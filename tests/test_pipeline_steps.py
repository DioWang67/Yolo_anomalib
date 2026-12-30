import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from core.config import DetectionConfig
from core.pipeline.context import DetectionContext
from core.pipeline.finalize import finalize_status
from core.pipeline.registry import PipelineEnv
from core.pipeline.steps import ColorCheckStep, CountCheckStep, PositionCheckStep, SaveResultsStep, SequenceCheckStep
from core.position_validator import (
    PositionValidator,
    _base_class_name,
    build_missing_item_locations,
)
from core.services.color_checker import ColorCheckerService


@pytest.fixture
def mock_env():
    """Provides a mock PipelineEnv for testing steps."""
    env = Mock(spec=PipelineEnv)
    env.logger = logging.getLogger(__name__)
    env.result_sink = MagicMock()
    env.config = DetectionConfig(weights="dummy.pt")  # Add required argument
    return env


@pytest.fixture
def base_context():
    """Provides a basic DetectionContext for tests."""
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    return DetectionContext(
        product="TestProduct",
        area="TestArea",
        inference_type="yolo",
        frame=frame,
        processed_image=frame,  # Add required argument
        result={"detections": [], "missing_items": []},
        status="PASS",
        config=DetectionConfig(weights="dummy.pt"),
    )


_POSITION_CONFIG = {
    "TestProduct": {
        "TestArea": {
            "enabled": True,
            "expected_boxes": {"LED1": {"x1": 40, "y1": 40, "x2": 60, "y2": 60}},
            "tolerance": 10,
            "tolerance_unit": "pixel",
        }
    }
}


class _BrokenEnabledFlagConfig(DetectionConfig):
    """Config whose position enable flag cannot be read at all."""

    def is_position_check_enabled(self, product, area):
        raise KeyError("simulated config defect")


class _BrokenEvaluateConfig(DetectionConfig):
    """Enable flag reads fine; the lookup inside evaluate_status then fails.

    Mirrors a config that degrades after the step already committed to running,
    which is the only way to reach the evaluation except block now that the
    enable-flag lookup fails closed.
    """

    def is_position_check_enabled(self, product, area):
        calls = getattr(self, "_enabled_calls", 0) + 1
        self._enabled_calls = calls
        if calls == 1:
            return True
        raise KeyError("simulated evaluate defect")


class TestPositionCheckStep:
    def test_run_with_no_detections(self, mock_env, base_context):
        """Test that status remains PASS when there are no detections to check."""
        step = PositionCheckStep(mock_env.logger, base_context.product, base_context.area)
        step.run(base_context)
        assert base_context.status == "PASS"

    def test_run_with_all_positions_ok(self, mock_env, base_context):
        """Test that status remains PASS when all detections have position_status 'OK'."""
        base_context.result["detections"] = [
            {"class": "J1", "position_status": "OK"},
            {"class": "LED1", "position_status": "OK"},
        ]
        step = PositionCheckStep(mock_env.logger, base_context.product, base_context.area)
        step.run(base_context)
        assert base_context.status == "PASS"

    def test_run_with_one_position_wrong_fails_context(self, mock_env, base_context):
        """Test that status becomes FAIL if a detection's position is outside tolerance."""
        base_context.status = "PASS"
        base_context.config.position_config = {
            "TestProduct": {
                "TestArea": {
                    "enabled": True,
                    "expected_boxes": {"LED1": {"x1": 40, "y1": 40, "x2": 60, "y2": 60}},
                    "tolerance": 10,
                    "tolerance_unit": "pixel",
                }
            }
        }
        base_context.result["detections"] = [
            {"class": "J1", "cx": 10, "cy": 10},  # No config, will be marked UNEXPECTED but should not fail the step
            {"class": "LED1", "cx": 99, "cy": 99}, # Has config, is outside tolerance
        ]
        # Force the step to run even if the global config flag isn't set
        step = PositionCheckStep(mock_env.logger, base_context.product, base_context.area, options={'force': True})
        step.run(base_context)
        assert base_context.status == "DETECTION_FAIL"

    def test_run_with_missing_items_fails_context(self, mock_env, base_context):
        """Test that status becomes FAIL if there are missing items."""
        base_context.status = "PASS"
        base_context.config.position_config = {
            "TestProduct": {"TestArea": {"enabled": True}}
        }
        base_context.result["missing_items"] = ["J2"]
        step = PositionCheckStep(mock_env.logger, base_context.product, base_context.area)
        step.run(base_context)
        assert base_context.status == "DETECTION_FAIL"

    def test_run_does_not_change_existing_fail_status(self, mock_env, base_context):
        """Test that an existing FAIL status is not incorrectly changed to PASS."""
        base_context.status = "FAIL"
        base_context.result["detections"] = [
            {"class": "J1", "position_status": "OK"},
        ]
        step = PositionCheckStep(mock_env.logger, base_context.product, base_context.area)
        step.run(base_context)
        assert base_context.status == "FAIL"

    def test_position_pass_does_not_clear_an_earlier_failure(
        self, mock_env, base_context
    ):
        """The step may downgrade to FAIL; it may never publish PASS.

        It sees only position and missing items. An earlier ColorCheckStep
        FAIL is invisible to it, so writing its own PASS here would overwrite
        a real defect. Only finalize_status, which sees every dimension, may
        declare PASS.
        """
        base_context.config.position_config = _POSITION_CONFIG
        base_context.result["detections"] = [{"class": "LED1", "cx": 50, "cy": 50}]
        base_context.color_result = {"is_ok": False, "items": []}
        base_context.status = "DETECTION_FAIL"

        PositionCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)

        assert base_context.result["detections"][0]["position_status"] == "CORRECT"
        assert base_context.status == "DETECTION_FAIL"

        finalize_status(base_context)

        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["decision"]["reasons"] == []

    def test_position_pass_still_allows_finalize_to_declare_pass(
        self, mock_env, base_context
    ):
        """Downgrade-only must not strand a genuinely good board in FAIL."""
        base_context.config.position_config = _POSITION_CONFIG
        base_context.result["detections"] = [{"class": "LED1", "cx": 50, "cy": 50}]
        base_context.color_result = {"is_ok": True, "items": []}
        base_context.status = "DETECTION_FAIL"

        PositionCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)
        finalize_status(base_context)

        assert base_context.status == "PASS"

    # --- config lookup failure must not read as "disabled" --------------------

    def test_config_lookup_failure_is_not_treated_as_disabled(
        self, mock_env, base_context
    ):
        """A failed enable-flag lookup must fail closed, not skip the check."""
        base_context.config = _BrokenEnabledFlagConfig(weights="dummy.pt")
        base_context.config.position_config = _POSITION_CONFIG
        base_context.result["detections"] = [{"class": "LED1", "cx": 99, "cy": 99}]

        PositionCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)

        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["position_check"]["is_ok"] is False
        assert (
            base_context.result["position_check"]["status"]
            == "position_config_lookup_failed"
        )
        assert "Position config lookup failed" in (
            base_context.result["position_check"]["error"]
        )

    def test_config_lookup_failure_survives_finalize_status(
        self, mock_env, base_context
    ):
        """The step-level FAIL must not be recomputed away by finalize_status."""
        base_context.config = _BrokenEnabledFlagConfig(weights="dummy.pt")
        base_context.config.position_config = _POSITION_CONFIG
        base_context.result["detections"] = [{"class": "LED1", "cx": 99, "cy": 99}]
        base_context.color_result = None

        PositionCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)
        assert base_context.status == "DETECTION_FAIL"

        finalize_status(base_context)

        assert base_context.status == "DETECTION_FAIL"

    # --- an expected part without a standard box was never position-checked ----

    def _run_without_led2_box(self, mock_env, ctx, **result):
        ctx.config.position_config = _POSITION_CONFIG
        ctx.config.expected_items = {"TestProduct": {"TestArea": ["LED1", "LED2"]}}
        ctx.result.update(result)
        PositionCheckStep(mock_env.logger, ctx.product, ctx.area).run(ctx)

    def test_a_missing_standard_box_fails_the_step_and_the_board(
        self, mock_env, base_context
    ):
        self._run_without_led2_box(
            mock_env,
            base_context,
            detections=[
                {"class": "LED1", "cx": 50, "cy": 50},
                {"class": "LED2", "cx": 10, "cy": 10},
            ],
        )

        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["position_check"]["status"] == "position_boxes_missing"
        assert "LED2" in base_context.result["error"]
        # Not judged is neither in the wrong place nor an extra part.
        assert [d["position_status"] for d in base_context.result["detections"]] == [
            "CORRECT",
            "UNKNOWN",
        ]
        finalize_status(base_context)
        assert base_context.status == "DETECTION_FAIL"

    def test_a_missing_standard_box_does_not_hide_a_missing_part(
        self, mock_env, base_context
    ):
        self._run_without_led2_box(
            mock_env,
            base_context,
            detections=[{"class": "LED1", "cx": 50, "cy": 50}],
            missing_items=["LED2"],
        )
        finalize_status(base_context)

        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["decision"]["reasons"] == ["MISSING"]

    def test_config_lookup_failure_is_logged_with_context(
        self, mock_env, base_context, caplog
    ):
        base_context.config = _BrokenEnabledFlagConfig(weights="dummy.pt")
        base_context.config.position_config = _POSITION_CONFIG
        base_context.result["detections"] = [{"class": "LED1", "cx": 99, "cy": 99}]

        with caplog.at_level(logging.ERROR):
            PositionCheckStep(
                mock_env.logger, base_context.product, base_context.area
            ).run(base_context)

        assert "Position check config lookup failed" in caplog.text
        assert "TestProduct" in caplog.text
        assert "TestArea" in caplog.text
        assert "simulated config defect" in caplog.text

    def test_explicitly_disabled_still_skips(self, mock_env, base_context):
        """A successful lookup returning False keeps the long-standing skip."""
        base_context.config.position_config = {
            "TestProduct": {"TestArea": {"enabled": False}}
        }
        base_context.result["detections"] = [{"class": "LED1", "cx": 99, "cy": 99}]

        PositionCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)

        assert base_context.status == "PASS"
        assert "position_check" not in base_context.result
        assert "position_status" not in base_context.result["detections"][0]

    def test_enabled_and_position_ok_still_passes(self, mock_env, base_context):
        base_context.config.position_config = _POSITION_CONFIG
        base_context.result["detections"] = [{"class": "LED1", "cx": 50, "cy": 50}]
        base_context.color_result = None

        PositionCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)
        assert base_context.status == "PASS"

        finalize_status(base_context)
        assert base_context.status == "PASS"

    def test_enabled_and_position_wrong_still_fails(self, mock_env, base_context):
        base_context.config.position_config = _POSITION_CONFIG
        base_context.result["detections"] = [{"class": "LED1", "cx": 99, "cy": 99}]
        base_context.color_result = None

        PositionCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)
        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["detections"][0]["position_status"] == "WRONG"

        finalize_status(base_context)
        assert base_context.status == "DETECTION_FAIL"

    def test_position_evaluation_error_is_recovered_by_finalize(
        self, mock_env, base_context
    ):
        """Locks in the safety net the L612 soft-fail deliberately relies on.

        ``evaluate_status`` failing loses the step-level verdict, but ``validate``
        already annotated ``position_status``, so finalize_status re-derives the
        same FAIL. If this ever breaks, that except block must become fail-closed.
        """
        base_context.config = _BrokenEvaluateConfig(weights="dummy.pt")
        base_context.config.position_config = _POSITION_CONFIG
        base_context.result["detections"] = [{"class": "LED1", "cx": 99, "cy": 99}]
        base_context.color_result = None

        PositionCheckStep(
            mock_env.logger,
            base_context.product,
            base_context.area,
            options={"force": True},
        ).run(base_context)

        # The step itself could not publish a verdict...
        assert base_context.status == "PASS"
        # ...but validate() left the evidence behind.
        assert base_context.result["detections"][0]["position_status"] == "WRONG"

        finalize_status(base_context)

        # ...so the FAIL is recovered rather than lost.
        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["decision"]["reasons"] == ["POSITION_SHIFT"]

    def test_position_evaluation_error_is_logged_with_context(
        self, mock_env, base_context, caplog
    ):
        base_context.config = _BrokenEvaluateConfig(weights="dummy.pt")
        base_context.config.position_config = _POSITION_CONFIG
        base_context.result["detections"] = [{"class": "LED1", "cx": 99, "cy": 99}]

        with caplog.at_level(logging.WARNING):
            PositionCheckStep(
                mock_env.logger,
                base_context.product,
                base_context.area,
                options={"force": True},
            ).run(base_context)

        assert "Position check evaluation failed" in caplog.text
        assert "TestProduct" in caplog.text
        assert "TestArea" in caplog.text


class TestSaveResultsStep:
    def test_run_calls_result_sink_save(self, mock_env, base_context):
        """Test that the step correctly calls the result_sink's save method."""
        mock_sink = mock_env.result_sink
        mock_sink.save.return_value = {
            "original_path": "path/to/orig.jpg",
            "annotated_path": "path/to/anno.jpg",
        }

        step = SaveResultsStep(mock_sink, mock_env.logger)
        step.run(base_context)

        # Verify that save was called once
        mock_sink.save.assert_called_once()
        mock_sink.flush_async.assert_called_once()
        mock_sink.flush.assert_not_called()

        # Verify the context's save_result is populated
        assert base_context.save_result is not None
        assert base_context.save_result["original_path"] == "path/to/orig.jpg"

    def test_run_handles_yolo_parameters_correctly(self, mock_env, base_context):
        """Test that parameters for a YOLO inference are passed correctly to the sink."""
        base_context.inference_type = "yolo"
        base_context.result = {
            "detections": [{"class": "J1"}],
            "missing_items": ["J2"],
            "result_frame": np.zeros((50, 50, 3), dtype=np.uint8),
        }
        base_context.color_result = {"is_ok": False}

        mock_sink = mock_env.result_sink
        step = SaveResultsStep(mock_sink, mock_env.logger)
        step.run(base_context)

        # Check that save was called with the correct keyword arguments
        mock_sink.save.assert_called_with(
            frame=base_context.frame,
            processed_image=base_context.processed_image,
            detections=base_context.result["detections"],
            status=base_context.status,
            detector="yolo",
            missing_items=base_context.result["missing_items"],
            anomaly_score=None,
            heatmap_path=None,
            product=base_context.product,
            area=base_context.area,
            ckpt_path=None,
            color_result=base_context.color_result,
            sequence_check=None,
            error_message=None,
            decision=None,
            model_info=None,
            inference_time=None,
            slot_mismatches=[],
        )

    def test_run_handles_anomalib_parameters_correctly(self, mock_env, base_context):
        """Test that parameters for an Anomalib inference are passed correctly to the sink."""
        base_context.inference_type = "anomalib"
        base_context.result = {
            "anomaly_score": 0.85,
            "output_path": "path/to/heatmap.jpg",
            "ckpt_path": "path/to/model.ckpt",
        }

        mock_sink = mock_env.result_sink
        step = SaveResultsStep(mock_sink, mock_env.logger)
        step.run(base_context)

        # Check that save was called with the correct keyword arguments
        mock_sink.save.assert_called_with(
            frame=base_context.frame,
            detections=[],
            status=base_context.status,
            detector="anomalib",
            missing_items=[],
            processed_image=base_context.processed_image,
            anomaly_score=0.85,
            heatmap_path="path/to/heatmap.jpg",
            ckpt_path="path/to/model.ckpt",
            product=base_context.product,
            area=base_context.area,
            color_result=None,
            sequence_check=None,
            error_message=None,
            decision=None,
            model_info=None,
            inference_time=None,
            slot_mismatches=[],
        )

    def test_run_handles_fusion_missing_items_with_anomaly_score(
        self, mock_env, base_context
    ):
        """Fusion must preserve YOLO missing items even when anomalib adds a score."""
        base_context.inference_type = "fusion"
        base_context.result = {
            "detections": [{"class": "J1"}],
            "missing_items": ["J2"],
            "anomaly_score": 0.42,
            "heatmap_path": "path/to/fusion_heatmap.jpg",
        }

        mock_sink = mock_env.result_sink
        step = SaveResultsStep(mock_sink, mock_env.logger)
        step.run(base_context)

        mock_sink.save.assert_called_with(
            frame=base_context.frame,
            detections=base_context.result["detections"],
            status=base_context.status,
            detector="fusion",
            missing_items=base_context.result["missing_items"],
            processed_image=base_context.processed_image,
            anomaly_score=0.42,
            heatmap_path="path/to/fusion_heatmap.jpg",
            product=base_context.product,
            area=base_context.area,
            ckpt_path=None,
            color_result=None,
            sequence_check=None,
            error_message=None,
            decision=None,
            model_info=None,
            inference_time=None,
            slot_mismatches=[],
        )

    def test_run_with_save_disabled_does_not_call_sink(self, mock_env, base_context):
        """Test that the sink is not called if the step is disabled in config."""
        mock_sink = mock_env.result_sink

        step = SaveResultsStep(mock_sink, mock_env.logger, options={"enabled": False})

        step.run(base_context)

@pytest.fixture
def mock_color_service():
    service = MagicMock(spec=ColorCheckerService)
    # Mock check_items to return a result object
    def fake_check_items(**kwargs):
        res = MagicMock()
        res.items = []
        res.to_dict.return_value = {"is_ok": True, "items": []}
        return res
    service.check_items.side_effect = fake_check_items
    return service

class TestColorCheckStep:
    def test_run_calls_color_service(self, mock_env, base_context, mock_color_service):
        mock_color_service.is_ready.return_value = True
        step = ColorCheckStep(mock_color_service, mock_env.logger)
        step.run(base_context)
        mock_color_service.check_items.assert_called_once()
        assert "color_result" in base_context.__dict__ or hasattr(base_context, "color_result")

    def test_run_updates_status_on_fail(self, mock_env, base_context, mock_color_service):
        mock_color_service.is_ready.return_value = True
        mock_it = MagicMock()
        mock_it.is_ok = False
        mock_it.index = 0
        mock_it.class_name = "LED"
        mock_it.best_color = "red"
        mock_it.diff = 10.0
        mock_it.threshold = 5.0

        mock_res = MagicMock()
        mock_res.items = [mock_it]
        mock_res.to_dict.return_value = {"is_ok": False, "items": [{"is_ok": False}]}

        # Override side_effect to use our mock_res
        mock_color_service.check_items.side_effect = None
        mock_color_service.check_items.return_value = mock_res

        step = ColorCheckStep(mock_color_service, mock_env.logger)
        step.run(base_context)
        assert base_context.status == "DETECTION_FAIL"

    def test_run_fails_closed_when_color_checker_not_ready(
        self, mock_env, base_context, mock_color_service
    ):
        mock_color_service.is_ready.return_value = False
        base_context.config.color_fail_closed = True

        step = ColorCheckStep(mock_color_service, mock_env.logger)
        step.run(base_context)

        mock_color_service.check_items.assert_not_called()
        assert base_context.status == "DETECTION_FAIL"
        assert base_context.color_result == {
            "is_ok": False,
            "items": [],
            "error": "Not loaded",
        }

    def test_run_can_skip_unavailable_color_checker_when_fail_closed_disabled(
        self, mock_env, base_context, mock_color_service
    ):
        mock_color_service.is_ready.return_value = False
        base_context.config.color_fail_closed = False

        step = ColorCheckStep(mock_color_service, mock_env.logger)
        step.run(base_context)

        mock_color_service.check_items.assert_not_called()
        assert base_context.status == "PASS"
        assert base_context.color_result["is_ok"] is False

    def _run_color_then_count(
        self, mock_env, base_context, mock_color_service, *, item: dict
    ) -> None:
        """Drive color check then count check over one mocked color item."""
        mock_color_service.is_ready.return_value = True
        base_context.config.expected_items = {
            "TestProduct": {"TestArea": ["Black"]}
        }
        base_context.result["detections"] = [
            {"class": "Black", "bbox": [0, 0, 10, 10]}
        ]
        mock_res = MagicMock()
        mock_res.items = [MagicMock(**item)]
        mock_res.to_dict.return_value = {"is_ok": False, "items": [dict(item)]}
        mock_color_service.check_items.side_effect = None
        mock_color_service.check_items.return_value = mock_res

        ColorCheckStep(mock_color_service, mock_env.logger).run(base_context)
        CountCheckStep(
            mock_env.logger,
            base_context.product,
            base_context.area,
            options={"strict": True},
        ).run(base_context)

    def test_confident_color_mismatch_replaces_detector_class(
        self, mock_env, base_context, mock_color_service
    ):
        """A measurement that cleared its threshold outranks the detector.

        ``diff <= threshold`` means the color itself was measured reliably, so
        disagreeing with the detector is evidence against the *detector*.
        Keeping the detector class here made every downstream reason describe
        the misclassification instead of the board.
        """
        self._run_color_then_count(
            mock_env,
            base_context,
            mock_color_service,
            item={
                "index": 0,
                "class_name": "Black",
                "best_color": "Orange",
                "diff": 0.60,
                "threshold": 0.75,
                "is_ok": False,
                "measurement_is_ok": True,
            },
        )

        assert base_context.result["detections"][0]["verified_class"] == "Orange"
        # The board is now described as it actually is: the expected Black is
        # absent and a foreign Orange is present, rather than the previous
        # "everything matches, but the color check objects".
        assert base_context.result["missing_items"] == ["Black"]
        assert base_context.result["unexpected_items"] == ["Orange"]
        assert base_context.status == "DETECTION_FAIL"

    def test_low_confidence_color_failure_keeps_detector_class(
        self, mock_env, base_context, mock_color_service
    ):
        """An unreliable measurement carries no evidence, so it overrules nothing."""
        self._run_color_then_count(
            mock_env,
            base_context,
            mock_color_service,
            item={
                "index": 0,
                "class_name": "Black",
                "best_color": "Orange",
                "diff": 0.90,
                "threshold": 0.75,
                "is_ok": False,
                "measurement_is_ok": False,
            },
        )

        assert base_context.result["detections"][0]["verified_class"] == "Black"
        assert base_context.result["missing_items"] == []
        assert base_context.result["over_items"] == []
        assert base_context.status == "DETECTION_FAIL"

    def test_color_mismatch_never_turns_into_a_pass(
        self, mock_env, base_context, mock_color_service
    ):
        """Adopting the measured color must not soften the verdict.

        Correcting the label makes count check agree with the board, which on
        its own would clear the count FAIL. The color mismatch itself has to
        keep the verdict at FAIL so a swapped wire can never be shipped.
        """
        self._run_color_then_count(
            mock_env,
            base_context,
            mock_color_service,
            item={
                "index": 0,
                "class_name": "Orange",
                "best_color": "Black",
                "diff": 0.30,
                "threshold": 0.75,
                "is_ok": False,
                "measurement_is_ok": True,
            },
        )

        # Count check is satisfied by the corrected label ...
        assert base_context.result["detections"][0]["verified_class"] == "Black"
        assert base_context.result["missing_items"] == []
        assert base_context.result["over_items"] == []
        # ... yet the verdict still stands on the color mismatch alone.
        assert base_context.status == "DETECTION_FAIL"
        finalize_status(base_context)
        assert base_context.status == "DETECTION_FAIL"

    def test_color_fail_always_sets_detection_fail_status(
        self, mock_env, base_context, mock_color_service
    ):
        """The fail-closed enforcement point must not be guarded by a bare except."""
        mock_color_service.is_ready.return_value = True
        mock_res = MagicMock()
        mock_res.items = []
        mock_res.to_dict.return_value = {
            "is_ok": False,
            "items": [],
            "status": "evaluated",
        }
        mock_color_service.check_items.side_effect = None
        mock_color_service.check_items.return_value = mock_res

        ColorCheckStep(mock_color_service, mock_env.logger).run(base_context)

        assert base_context.status == "DETECTION_FAIL"

    def test_color_pass_leaves_status_untouched(
        self, mock_env, base_context, mock_color_service
    ):
        mock_color_service.is_ready.return_value = True
        mock_res = MagicMock()
        mock_res.items = []
        mock_res.to_dict.return_value = {
            "is_ok": True,
            "items": [],
            "status": "evaluated",
        }
        mock_color_service.check_items.side_effect = None
        mock_color_service.check_items.return_value = mock_res

        ColorCheckStep(mock_color_service, mock_env.logger).run(base_context)

        assert base_context.status == "PASS"

    def test_zero_detections_fails_closed_with_real_service(
        self, mock_env, base_context
    ):
        """No detections must FAIL rather than let the background decide."""

        class AlwaysOkChecker:
            supported_colors = ("Black",)

            def __init__(self):
                self.calls = 0

            def check(self, _image, allowed_colors=None):
                self.calls += 1
                return SimpleNamespace(
                    best_color="Black", diff=0.0, threshold=1.0, is_ok=True
                )

        checker = AlwaysOkChecker()
        service = ColorCheckerService()
        service._checker = checker
        base_context.config.expected_items = {"TestProduct": {"TestArea": ["Black"]}}
        base_context.result["detections"] = []

        ColorCheckStep(service, mock_env.logger).run(base_context)

        assert checker.calls == 0, "the full frame must never be color-checked"
        assert base_context.color_result["is_ok"] is False
        assert base_context.color_result["status"] == "no_detections"
        assert base_context.status == "DETECTION_FAIL"

    def test_detections_still_evaluated_normally_with_real_service(
        self, mock_env, base_context
    ):
        """The ROI path is untouched by the zero-detection guard."""

        class MatchingChecker:
            supported_colors = ("Black",)

            def __init__(self):
                self.calls = 0

            def check(self, _image, allowed_colors=None):
                self.calls += 1
                return SimpleNamespace(
                    best_color="Black", diff=0.0, threshold=1.0, is_ok=True
                )

        checker = MatchingChecker()
        service = ColorCheckerService()
        service._checker = checker
        base_context.config.expected_items = {"TestProduct": {"TestArea": ["Black"]}}
        base_context.result["detections"] = [
            {"class": "Black", "bbox": [0, 0, 10, 10]}
        ]

        ColorCheckStep(service, mock_env.logger).run(base_context)

        assert checker.calls == 1
        assert base_context.color_result["is_ok"] is True
        assert base_context.color_result["status"] == "evaluated"
        assert base_context.result["detections"][0]["verified_class"] == "Black"
        assert base_context.status == "PASS"

    def test_expected_items_are_forwarded_as_the_full_color_palette(
        self, mock_env, base_context, mock_color_service
    ):
        """Duplicate expected slots narrow to every configured color, not YOLO's guess."""
        mock_color_service.is_ready.return_value = True
        mock_result = MagicMock()
        mock_result.items = []
        mock_result.to_dict.return_value = {
            "is_ok": True,
            "items": [],
            "status": "evaluated",
        }
        mock_color_service.check_items.return_value = mock_result
        base_context.config.expected_items = {
            "TestProduct": {
                "TestArea": ["Red", "Green", "Orange", "Yellow", "Black", "Black"]
            }
        }

        ColorCheckStep(mock_color_service, mock_env.logger).run(base_context)

        candidates = mock_color_service.check_items.call_args.kwargs["candidates"]
        assert set(candidates) == {"Red", "Green", "Orange", "Yellow", "Black"}

    def test_candidate_lookup_failure_fails_closed(
        self, mock_env, base_context, mock_color_service
    ):
        """A broken expected-items config must not widen the color vocabulary."""
        mock_color_service.is_ready.return_value = True
        base_context.config.expected_items = None  # get_items_by_area -> AttributeError
        base_context.config.color_fail_closed = True

        ColorCheckStep(mock_color_service, mock_env.logger).run(base_context)

        mock_color_service.check_items.assert_not_called()
        assert base_context.status == "DETECTION_FAIL"
        assert base_context.color_result["is_ok"] is False
        assert base_context.color_result["status"] == "candidate_lookup_failed"

    def test_candidate_lookup_failure_is_logged_when_fail_closed_disabled(
        self, mock_env, base_context, mock_color_service, caplog
    ):
        """Degrading to an unrestricted vocabulary must never be silent."""
        mock_color_service.is_ready.return_value = True
        base_context.config.expected_items = None
        base_context.config.color_fail_closed = False

        with caplog.at_level(logging.WARNING):
            ColorCheckStep(mock_color_service, mock_env.logger).run(base_context)

        assert "Color candidate lookup failed" in caplog.text
        assert "unrestricted color vocabulary" in caplog.text
        mock_color_service.check_items.assert_called_once()
        assert mock_color_service.check_items.call_args.kwargs["candidates"] is None


class TestCountCheckStep:
    def test_run_pass(self, mock_env, base_context):
        base_context.config.expected_items = {"TestProduct": {"TestArea": ["LED", "J1"]}}
        base_context.result["detections"] = [{"class": "LED"}, {"class": "J1"}]
        step = CountCheckStep(mock_env.logger, base_context.product, base_context.area)
        step.run(base_context)
        assert base_context.status == "PASS"

    def test_run_fail_missing(self, mock_env, base_context):
        base_context.config.expected_items = {"TestProduct": {"TestArea": ["LED", "J1"]}}
        base_context.result["detections"] = [{"class": "LED"}] # J1 missing
        step = CountCheckStep(mock_env.logger, base_context.product, base_context.area)
        step.run(base_context)
        assert base_context.status == "DETECTION_FAIL"
        assert "J1" in base_context.result["missing_items"]

    def test_run_strict_publishes_over_item_facts_for_finalize(
        self, mock_env, base_context
    ):
        """The step publishes facts; finalize_status owns the decision.

        The step used to write ``result['decision']`` itself, which
        ``finalize_status`` then recomputed anyway. What matters is that the
        facts it leaves behind are enough for finalize to replace the stale
        MISSING verdict with UNEXPECTED_COMPONENT.
        """
        base_context.config.expected_items = {
            "TestProduct": {"TestArea": ["Black", "Green"]}
        }
        base_context.result["detections"] = [
            {"class": "Black"},
            {"class": "Black"},
            {"class": "Black", "verified_class": "Green"},
        ]
        base_context.result["decision"] = {
            "status": "FAIL",
            "reasons": ["MISSING"],
            "details": [{"reason": "MISSING", "items": ["Green"]}],
        }

        step = CountCheckStep(
            mock_env.logger,
            base_context.product,
            base_context.area,
            options={"strict": True},
        )
        step.run(base_context)

        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["missing_items"] == []
        assert base_context.result["over_items"] == ["Black"]
        assert base_context.result["unexpected_items"] == ["Black"]

        finalize_status(base_context)

        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["decision"]["reasons"] == ["UNEXPECTED_COMPONENT"]

    def test_strict_run_reports_a_foreign_class_as_unexpected(
        self, mock_env, base_context
    ):
        """A class outside the expected set must survive the strict rewrite.

        ``detected_counter`` only counts classes inside the expected set, so a
        foreign class can never appear in ``over_items``. Assigning
        ``unexpected_items = over_items`` therefore deleted every
        UNEXPECTED_COMPONENT signal and let a board carrying a foreign part
        pass; the list is now recomputed from the effective detections.
        """
        base_context.config.expected_items = {
            "TestProduct": {"TestArea": ["Red", "Green"]}
        }
        base_context.result["detections"] = [
            {"class": "Red"},
            {"class": "Green"},
            {"class": "Blue"},
        ]

        CountCheckStep(
            mock_env.logger,
            base_context.product,
            base_context.area,
            options={"strict": True},
        ).run(base_context)

        assert base_context.result["unexpected_items"] == ["Blue"]
        assert base_context.result["over_items"] == []

        finalize_status(base_context)

        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["decision"]["reasons"] == ["UNEXPECTED_COMPONENT"]

    def test_strict_run_reports_foreign_classes_and_surplus_together(
        self, mock_env, base_context
    ):
        base_context.config.expected_items = {
            "TestProduct": {"TestArea": ["Red"]}
        }
        base_context.result["detections"] = [
            {"class": "Red"},
            {"class": "Red"},
            {"class": "Blue"},
        ]

        CountCheckStep(
            mock_env.logger,
            base_context.product,
            base_context.area,
            options={"strict": True},
        ).run(base_context)

        # Foreign classes first, then surplus expected parts with their
        # multiplicity preserved.
        assert base_context.result["unexpected_items"] == ["Blue", "Red"]
        assert base_context.result["over_items"] == ["Red"]

    def test_strict_run_uses_the_color_corrected_class(self, mock_env, base_context):
        """A class the color checker corrected into range is not foreign."""
        base_context.config.expected_items = {
            "TestProduct": {"TestArea": ["Red", "Green"]}
        }
        base_context.result["detections"] = [
            {"class": "Red", "verified_class": "Red"},
            {"class": "Blue", "verified_class": "Green"},
        ]

        CountCheckStep(
            mock_env.logger,
            base_context.product,
            base_context.area,
            options={"strict": True},
        ).run(base_context)

        assert base_context.result["unexpected_items"] == []
        assert base_context.result["missing_items"] == []

    def test_strict_run_drops_a_stale_unexpected_entry(self, mock_env, base_context):
        """Recomputation must clear an entry the effective detections refute.

        Guards the counterpart risk of the fix above: preserving the incoming
        list instead of recomputing it would resurrect a class the duplicate
        filter or color checker has already invalidated.
        """
        base_context.config.expected_items = {
            "TestProduct": {"TestArea": ["Red"]}
        }
        base_context.result["detections"] = [{"class": "Red"}]
        base_context.result["unexpected_items"] = ["Orange"]

        CountCheckStep(
            mock_env.logger,
            base_context.product,
            base_context.area,
            options={"strict": True},
        ).run(base_context)

        assert base_context.result["unexpected_items"] == []

        finalize_status(base_context)

        assert base_context.status == "PASS"

    def test_non_strict_run_leaves_unexpected_items_untouched(
        self, mock_env, base_context
    ):
        base_context.config.expected_items = {
            "TestProduct": {"TestArea": ["Red"]}
        }
        base_context.result["detections"] = [{"class": "Red"}, {"class": "Red"}]
        base_context.result["unexpected_items"] = ["Blue"]

        CountCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)

        assert base_context.result["unexpected_items"] == ["Blue"]

    def test_step_no_longer_publishes_a_provisional_decision(
        self, mock_env, base_context
    ):
        """Only finalize_status may write ``result['decision']``."""
        base_context.config.expected_items = {"TestProduct": {"TestArea": ["LED"]}}
        base_context.result["detections"] = [{"class": "LED"}]

        CountCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)

        assert "decision" not in base_context.result

    def test_expected_items_lookup_failure_fails_closed(self, mock_env, base_context):
        """An unreadable expectation must not be treated as 'nothing expected'."""
        base_context.config.expected_items = None  # -> AttributeError
        base_context.result["detections"] = [{"class": "LED"}]

        CountCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)

        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["count_check"]["is_ok"] is False
        assert (
            base_context.result["count_check"]["status"]
            == "expected_items_lookup_failed"
        )
        assert "Expected items lookup failed" in (
            base_context.result["count_check"]["error"]
        )

    @pytest.mark.parametrize(
        "expected_items",
        (
            None,
            "not-a-mapping",
            [1, 2, 3],
        ),
    )
    def test_expected_items_lookup_failure_variants_fail_closed(
        self, mock_env, base_context, expected_items
    ):
        base_context.config.expected_items = expected_items

        CountCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)

        assert base_context.status == "DETECTION_FAIL"
        assert (
            base_context.result["count_check"]["status"]
            == "expected_items_lookup_failed"
        )

    def test_non_iterable_expected_items_fails_closed(self, mock_env, base_context):
        """A malformed value that breaks normalization is a lookup failure too."""
        base_context.config.expected_items = {"TestProduct": {"TestArea": 5}}

        CountCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)

        assert base_context.status == "DETECTION_FAIL"
        assert (
            base_context.result["count_check"]["status"]
            == "expected_items_lookup_failed"
        )

    def test_expected_items_lookup_failure_is_logged(
        self, mock_env, base_context, caplog
    ):
        base_context.config.expected_items = None

        with caplog.at_level(logging.ERROR):
            CountCheckStep(
                mock_env.logger, base_context.product, base_context.area
            ).run(base_context)

        assert "Count check expected-items lookup failed" in caplog.text
        assert "TestProduct" in caplog.text
        assert "TestArea" in caplog.text

    def test_lookup_failure_is_not_confused_with_absent_expectation(
        self, mock_env, base_context
    ):
        """The two cases must produce visibly different outcomes."""
        failed_ctx = base_context
        failed_ctx.config.expected_items = None
        CountCheckStep(
            mock_env.logger, failed_ctx.product, failed_ctx.area
        ).run(failed_ctx)

        absent_ctx = DetectionContext(
            product="TestProduct",
            area="TestArea",
            inference_type="yolo",
            frame=np.zeros((100, 100, 3), dtype=np.uint8),
            processed_image=np.zeros((100, 100, 3), dtype=np.uint8),
            result={"detections": [], "missing_items": []},
            status="PASS",
            config=DetectionConfig(weights="dummy.pt"),
        )
        absent_ctx.config.expected_items = {"TestProduct": {"TestArea": []}}
        CountCheckStep(
            mock_env.logger, absent_ctx.product, absent_ctx.area
        ).run(absent_ctx)

        assert failed_ctx.status == "DETECTION_FAIL"
        assert "count_check" in failed_ctx.result
        # Unchanged legacy behavior: a genuinely empty expectation skips quietly.
        assert absent_ctx.status == "PASS"
        assert "count_check" not in absent_ctx.result

    def test_absent_expected_items_still_skips_quietly(self, mock_env, base_context):
        base_context.config.expected_items = {"TestProduct": {}}
        base_context.result["detections"] = [{"class": "LED"}]

        CountCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)

        assert base_context.status == "PASS"
        assert "count_check" not in base_context.result

    def test_lookup_failure_survives_finalize_status(self, mock_env, base_context):
        """finalize_status recomputes the verdict; the FAIL must not be lost."""
        base_context.config.expected_items = None
        base_context.color_result = None

        CountCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)
        assert base_context.status == "DETECTION_FAIL"

        finalize_status(base_context)

        assert base_context.status == "DETECTION_FAIL"

    def test_normal_count_pass_survives_finalize_status(self, mock_env, base_context):
        base_context.config.expected_items = {"TestProduct": {"TestArea": ["LED"]}}
        base_context.result["detections"] = [{"class": "LED"}]
        base_context.color_result = None

        CountCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)
        finalize_status(base_context)

        assert base_context.status == "PASS"
        assert base_context.result["count_check"]["is_ok"] is True
        assert "status" not in base_context.result["count_check"]

    def test_normal_count_fail_survives_finalize_status(self, mock_env, base_context):
        base_context.config.expected_items = {"TestProduct": {"TestArea": ["LED", "J1"]}}
        base_context.result["detections"] = [{"class": "LED"}]
        base_context.color_result = None

        CountCheckStep(
            mock_env.logger, base_context.product, base_context.area
        ).run(base_context)
        finalize_status(base_context)

        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["missing_items"] == ["J1"]

    def test_run_skips_inference_error(self, mock_env, base_context):
        base_context.status = "INFERENCE_ERROR"
        base_context.result = {
            "status": "INFERENCE_ERROR",
            "error": "backend unavailable",
            "detections": [],
            "missing_items": [],
        }
        base_context.config.expected_items = {"TestProduct": {"TestArea": ["LED", "J1"]}}
        step = CountCheckStep(mock_env.logger, base_context.product, base_context.area)
        step.run(base_context)
        assert base_context.status == "INFERENCE_ERROR"
        assert "count_check" not in base_context.result
        assert base_context.result["missing_items"] == []


class TestSequenceCheckErrorHandling:
    def test_run_skips_inference_error(self, mock_env, base_context):
        base_context.status = "INFERENCE_ERROR"
        base_context.result = {
            "status": "INFERENCE_ERROR",
            "error": "backend unavailable",
            "detections": [],
            "missing_items": [],
        }
        step = SequenceCheckStep(
            mock_env.logger,
            base_context.product,
            base_context.area,
            options={"expected": ["Red", "Green"]},
        )
        step.run(base_context)
        assert base_context.status == "INFERENCE_ERROR"
        assert "sequence_check" not in base_context.result

    def test_run_marks_detection_fail_when_sequence_mismatch(self, mock_env, base_context):
        base_context.result["detections"] = [
            {"class": "Green", "bbox": [0, 0, 10, 10]},
            {"class": "Red", "bbox": [20, 0, 30, 10]},
        ]
        step = SequenceCheckStep(
            mock_env.logger,
            base_context.product,
            base_context.area,
            options={"expected": ["Red", "Green"]},
        )
        step.run(base_context)
        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["sequence_check"]["reason"] == "order_mismatch"

def _make_pos_config(
    expected_boxes: dict,
    tolerance: float = 5.0,
    tolerance_unit: str = "pixel",
    mode: str = "center",
    imgsz: int = 640,
    enabled: bool = True,
    alignment: dict | None = None,
) -> DetectionConfig:
    """Build a DetectionConfig with position_config wired up."""
    cfg = DetectionConfig(weights="dummy.pt")
    cfg.position_config = {
        "P": {
            "A": {
                "enabled": enabled,
                "expected_boxes": expected_boxes,
                "tolerance": tolerance,
                "tolerance_unit": tolerance_unit,
                "mode": mode,
                "imgsz": imgsz,
                "alignment": alignment or {},
            }
        }
    }
    return cfg


def _det(cls: str, cx: float, cy: float, bbox=None) -> dict:
    """Shorthand for a detection dict."""
    d: dict[str, Any] = {
        "class": cls,
        "cx": cx,
        "cy": cy,
        "confidence": 0.9,
    }
    if bbox is not None:
        d["bbox"] = bbox
    return d


class TestBaseClassNameInference:
    def test_plain(self):
        assert _base_class_name("LED") == "LED"

    def test_indexed(self):
        assert _base_class_name("LED#0") == "LED"
        assert _base_class_name("LED#12") == "LED"

    def test_non_numeric_hash(self):
        assert _base_class_name("C#Sharp") == "C#Sharp"


class TestMissingItemLocations:
    def test_build_missing_item_locations_requires_enabled_position_check(self):
        cfg = _make_pos_config(
            {"part_b": {"x1": 50, "y1": 10, "x2": 70, "y2": 30}},
            enabled=False,
        )

        locations = build_missing_item_locations(cfg, "P", "A", ["part_b"])

        assert locations == []

    def test_build_missing_item_locations_uses_layout_alignment(self):
        cfg = _make_pos_config(
            {
                "part_a": {"x1": 10, "y1": 10, "x2": 30, "y2": 30},
                "part_b": {"x1": 50, "y1": 10, "x2": 70, "y2": 30},
            }
        )

        locations = build_missing_item_locations(
            cfg,
            "P",
            "A",
            ["part_b"],
            detections=[
                {
                    "class": "part_a",
                    "position_expected_key": "part_a",
                    "position_layout_alignment": {
                        "dx": 5.0,
                        "dy": -3.0,
                        "source_count": 2,
                    },
                }
            ],
        )

        assert locations == [
            {
                "class": "part_b",
                "expected_key": "part_b",
                "bbox": [55, 7, 75, 27],
                "reason": "missing",
            }
        ]

    def test_build_missing_item_locations_skips_occupied_instance(self):
        cfg = _make_pos_config(
            {
                "Black#0": {"x1": 10, "y1": 10, "x2": 30, "y2": 30},
                "Black#1": {"x1": 50, "y1": 10, "x2": 70, "y2": 30},
            }
        )

        locations = build_missing_item_locations(
            cfg,
            "P",
            "A",
            ["Black"],
            detections=[{"position_expected_key": "Black#0"}],
        )

        assert locations == [
            {
                "class": "Black",
                "expected_key": "Black#1",
                "bbox": [50, 10, 70, 30],
                "reason": "missing",
            }
        ]


class TestEuclideanDistance:
    """Verify center mode uses Euclidean (not Chebyshev) distance."""

    def test_diagonal_offset_euclidean(self):
        """A point at (7,7) from center is ~9.9px away (Euclidean), not 7 (Chebyshev)."""
        boxes = {"W": {"x1": 90, "y1": 90, "x2": 110, "y2": 110}}  # center (100, 100)
        cfg = _make_pos_config(boxes, tolerance=9.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([_det("W", 107.0, 107.0)])
        # Euclidean: sqrt(7^2+7^2) ≈ 9.899 > 9 → WRONG
        assert dets[0]["position_status"] == "WRONG"

    def test_diagonal_offset_within_tolerance(self):
        boxes = {"W": {"x1": 90, "y1": 90, "x2": 110, "y2": 110}}
        cfg = _make_pos_config(boxes, tolerance=10.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([_det("W", 107.0, 107.0)])
        # Euclidean: ~9.899 < 10 → CORRECT
        assert dets[0]["position_status"] == "CORRECT"

    def test_axial_offset(self):
        """Pure horizontal offset: Euclidean == axial distance."""
        boxes = {"W": {"x1": 90, "y1": 90, "x2": 110, "y2": 110}}
        cfg = _make_pos_config(boxes, tolerance=5.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([_det("W", 106.0, 100.0)])
        # Euclidean: 6 > 5 → WRONG
        assert dets[0]["position_status"] == "WRONG"


class TestIoUMode:
    """Test IoU-based position validation."""

    def test_perfect_overlap(self):
        boxes = {"W": {"x1": 100, "y1": 100, "x2": 200, "y2": 200}}
        cfg = _make_pos_config(boxes, tolerance=50.0, tolerance_unit="pixel", mode="iou")
        v = PositionValidator(cfg, "P", "A")
        # Detection bbox exactly matches expected → IoU=1.0, error=0.0
        dets = v.validate([_det("W", 150.0, 150.0, bbox=[100, 100, 200, 200])])
        assert dets[0]["position_status"] == "CORRECT"
        assert dets[0]["position_error"] == pytest.approx(0.0, abs=0.01)

    def test_no_overlap(self):
        boxes = {"W": {"x1": 100, "y1": 100, "x2": 200, "y2": 200}}
        cfg = _make_pos_config(boxes, tolerance=50.0, tolerance_unit="pixel", mode="iou")
        v = PositionValidator(cfg, "P", "A")
        # Detection bbox has zero overlap → IoU=0.0, error=1.0
        dets = v.validate([_det("W", 400.0, 400.0, bbox=[300, 300, 400, 400])])
        assert dets[0]["position_status"] == "WRONG"
        assert dets[0]["position_error"] == pytest.approx(1.0, abs=0.01)

    def test_partial_overlap(self):
        boxes = {"W": {"x1": 100, "y1": 100, "x2": 200, "y2": 200}}
        cfg = _make_pos_config(boxes, tolerance=0.4, tolerance_unit="pixel", mode="iou")
        v = PositionValidator(cfg, "P", "A")
        # 50% overlap on x-axis → IoU = 50*100 / (100*100 + 100*100 - 50*100) ≈ 0.333
        # error = 1 - 0.333 ≈ 0.667 > 0.4 → WRONG
        dets = v.validate([_det("W", 175.0, 150.0, bbox=[150, 100, 250, 200])])
        assert dets[0]["position_status"] == "WRONG"


class TestBboxModeDeprecation:
    """Legacy 'bbox' mode should be treated as 'center'."""

    def test_bbox_treated_as_center(self):
        boxes = {"W": {"x1": 90, "y1": 90, "x2": 110, "y2": 110}}
        cfg = _make_pos_config(boxes, tolerance=15.0, tolerance_unit="pixel", mode="bbox")
        v = PositionValidator(cfg, "P", "A")
        assert v.mode == "center"
        dets = v.validate([_det("W", 100.0, 100.0)])
        assert dets[0]["position_status"] == "CORRECT"


class TestPerClassTolerance:
    """Per-class tolerance override via expected_box['tolerance']."""

    def test_tighter_per_class_causes_fail(self):
        boxes = {
            "W": {
                "x1": 90, "y1": 90, "x2": 110, "y2": 110,
                "tolerance": 0.5,  # per-class: 0.5% of 640 = 3.2px
            }
        }
        cfg = _make_pos_config(boxes, tolerance=20.0)  # global: 20px
        v = PositionValidator(cfg, "P", "A")
        # 5px offset > 3.2px per-class → WRONG
        dets = v.validate([_det("W", 105.0, 100.0)])
        assert dets[0]["position_status"] == "WRONG"

    def test_generous_per_class_allows_pass(self):
        boxes = {
            "W": {
                "x1": 90, "y1": 90, "x2": 110, "y2": 110,
                "tolerance": 50.0,  # per-class pixel
            }
        }
        cfg = _make_pos_config(boxes, tolerance=1.0, tolerance_unit="pixel")  # global: 1px
        v = PositionValidator(cfg, "P", "A")
        # 15px offset; per-class = 50px (pixel unit) → CORRECT
        dets = v.validate([_det("W", 115.0, 100.0)])
        assert dets[0]["position_status"] == "CORRECT"


class TestMultiInstanceMatching:
    """Multi-instance matching with #N indexed keys."""

    def test_two_instances_both_correct(self):
        boxes = {
            "LED#0": {"x1": 90, "y1": 90, "x2": 110, "y2": 110},
            "LED#1": {"x1": 290, "y1": 290, "x2": 310, "y2": 310},
        }
        cfg = _make_pos_config(boxes, tolerance=15.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([
            _det("LED", 100.0, 100.0),
            _det("LED", 300.0, 300.0),
        ])
        assert all(d["position_status"] == "CORRECT" for d in dets)

    def test_two_instances_one_wrong(self):
        boxes = {
            "LED#0": {"x1": 95, "y1": 95, "x2": 105, "y2": 105},
            "LED#1": {"x1": 295, "y1": 295, "x2": 305, "y2": 305},
        }
        cfg = _make_pos_config(boxes, tolerance=5.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([
            _det("LED", 100.0, 100.0),  # correct
            _det("LED", 500.0, 500.0),  # way off
        ])
        statuses = [d["position_status"] for d in dets]
        assert "CORRECT" in statuses
        assert "WRONG" in statuses

    def test_greedy_matches_nearest(self):
        """Order of detections shouldn't matter — greedy pairs nearest."""
        boxes = {
            "X#0": {"x1": 90, "y1": 90, "x2": 110, "y2": 110},   # center (100, 100)
            "X#1": {"x1": 290, "y1": 290, "x2": 310, "y2": 310},  # center (300, 300)
        }
        cfg = _make_pos_config(boxes, tolerance=15.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        # Reversed order — detection near X#1 first
        dets = v.validate([
            _det("X", 300.0, 300.0),
            _det("X", 100.0, 100.0),
        ])
        assert all(d["position_status"] == "CORRECT" for d in dets)


class TestPrecomputedCenter:
    """Verify that cx/cy in expected_boxes are preferred over bbox midpoint."""

    def test_uses_precomputed_center(self):
        boxes = {
            "W": {
                "x1": 90, "y1": 90, "x2": 110, "y2": 110,  # midpoint (100, 100)
                "cx": 95.0, "cy": 95.0,  # precomputed center differs
            }
        }
        cfg = _make_pos_config(boxes, tolerance=3.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        # Detection at (95, 95) — exactly at precomputed center → distance 0
        dets = v.validate([_det("W", 95.0, 95.0)])
        assert dets[0]["position_status"] == "CORRECT"
        assert dets[0]["position_error"] == pytest.approx(0.0, abs=0.01)

    def test_would_fail_without_precomputed(self):
        """Same scenario but if midpoint (100,100) were used, dist=7.07 > 3."""
        boxes = {
            "W": {
                "x1": 90, "y1": 90, "x2": 110, "y2": 110,
                "cx": 95.0, "cy": 95.0,
            }
        }
        cfg = _make_pos_config(boxes, tolerance=3.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        # Detection at (100, 100) — 7.07px from precomputed (95,95) → WRONG
        dets = v.validate([_det("W", 100.0, 100.0)])
        assert dets[0]["position_status"] == "WRONG"


class TestUnexpectedDetection:
    """Detection class not in expected_boxes → UNEXPECTED."""

    def test_unknown_class(self):
        boxes = {"W": {"x1": 90, "y1": 90, "x2": 110, "y2": 110}}
        cfg = _make_pos_config(boxes, tolerance=10.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([_det("Alien", 100.0, 100.0)])
        assert dets[0]["position_status"] == "UNEXPECTED"


class TestRegionMode:
    """Test region mode: point-to-rectangle edge distance."""

    def test_point_inside_region_passes(self):
        boxes = {"W": {"x1": 50, "y1": 50, "x2": 150, "y2": 150}}
        cfg = _make_pos_config(boxes, tolerance=5.0, tolerance_unit="pixel", mode="region")
        v = PositionValidator(cfg, "P", "A")
        # Point inside box → edge_distance = 0 < 5 → CORRECT
        dets = v.validate([_det("W", 100.0, 100.0)])
        assert dets[0]["position_status"] == "CORRECT"
        assert dets[0]["position_error"] == pytest.approx(0.0)

    def test_point_outside_region_fails(self):
        boxes = {"W": {"x1": 50, "y1": 50, "x2": 150, "y2": 150}}
        cfg = _make_pos_config(boxes, tolerance=5.0, tolerance_unit="pixel", mode="region")
        v = PositionValidator(cfg, "P", "A")
        # Point at (160, 100) → edge_distance = 10 > 5 → WRONG
        dets = v.validate([_det("W", 160.0, 100.0)])
        assert dets[0]["position_status"] == "WRONG"

    def test_point_on_edge_passes(self):
        boxes = {"W": {"x1": 50, "y1": 50, "x2": 150, "y2": 150}}
        cfg = _make_pos_config(boxes, tolerance=1.0, tolerance_unit="pixel", mode="region")
        v = PositionValidator(cfg, "P", "A")
        # Point exactly on edge → edge_distance = 0
        dets = v.validate([_det("W", 50.0, 100.0)])
        assert dets[0]["position_status"] == "CORRECT"


class TestMissingCxCyHandling:
    """Detection with missing or invalid center coordinates."""

    def test_missing_cx_cy_marks_unknown(self):
        boxes = {"W": {"x1": 90, "y1": 90, "x2": 110, "y2": 110}}
        cfg = _make_pos_config(boxes, tolerance=10.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        bad_det: dict[str, Any] = {"class": "W", "confidence": 0.9}
        dets = v.validate([bad_det])
        assert dets[0]["position_status"] == "UNKNOWN"

    def test_invalid_cx_cy_marks_error(self):
        boxes = {"W": {"x1": 90, "y1": 90, "x2": 110, "y2": 110}}
        cfg = _make_pos_config(boxes, tolerance=10.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        bad_det: dict[str, Any] = {"class": "W", "cx": "abc", "cy": "xyz", "confidence": 0.9}
        dets = v.validate([bad_det])
        assert dets[0]["position_status"] == "ERROR"

    def test_out_of_bounds_marks_invalid(self):
        boxes = {"W": {"x1": 90, "y1": 90, "x2": 110, "y2": 110}}
        cfg = _make_pos_config(boxes, tolerance=10.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([_det("W", -10.0, 100.0)])
        assert dets[0]["position_status"] == "INVALID"


class TestGreedyAssignEdgeCases:
    """Edge cases for _greedy_assign()."""

    def test_empty_candidates(self):
        boxes = {
            "LED#0": {"x1": 90, "y1": 90, "x2": 110, "y2": 110},
            "LED#1": {"x1": 290, "y1": 290, "x2": 310, "y2": 310},
        }
        cfg = _make_pos_config(boxes, tolerance=10.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        # No detections for LED → both unassigned
        dets = v.validate([_det("Other", 100.0, 100.0)])
        assert dets[0]["position_status"] == "UNEXPECTED"

    def test_more_detections_than_keys(self):
        boxes = {"LED#0": {"x1": 95, "y1": 95, "x2": 105, "y2": 105}}
        cfg = _make_pos_config(boxes, tolerance=10.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([
            _det("LED", 100.0, 100.0),
            _det("LED", 200.0, 200.0),  # extra, no matching key
        ])
        statuses = [d["position_status"] for d in dets]
        assert "CORRECT" in statuses

    def test_candidate_without_cx_cy_skipped_in_matching(self):
        boxes = {
            "LED#0": {"x1": 95, "y1": 95, "x2": 105, "y2": 105},
        }
        cfg = _make_pos_config(boxes, tolerance=10.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        bad_det: dict[str, Any] = {"class": "LED", "confidence": 0.9}
        dets = v.validate([bad_det])
        assert dets[0]["position_status"] == "UNKNOWN"


class TestIoUFallback:
    """IoU mode edge cases."""

    def test_iou_without_bbox_falls_back(self):
        boxes = {"W": {"x1": 100, "y1": 100, "x2": 200, "y2": 200}}
        cfg = _make_pos_config(boxes, tolerance=50.0, tolerance_unit="pixel", mode="iou")
        v = PositionValidator(cfg, "P", "A")
        # Detection without bbox → falls back to edge distance
        dets = v.validate([_det("W", 150.0, 150.0)])  # no bbox
        assert dets[0]["position_status"] in {"CORRECT", "WRONG"}

    def test_iou_zero_area_box(self):
        """Zero-area expected box should not crash."""
        boxes = {"W": {"x1": 100, "y1": 100, "x2": 100, "y2": 100}}
        cfg = _make_pos_config(boxes, tolerance=50.0, tolerance_unit="pixel", mode="iou")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([_det("W", 100.0, 100.0, bbox=[90, 90, 110, 110])])
        assert dets[0]["position_status"] in {"CORRECT", "WRONG"}


class TestComputeIoU:
    """Direct unit tests for _compute_iou static method."""

    def test_perfect(self):
        assert PositionValidator._compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0

    def test_no_overlap(self):
        assert PositionValidator._compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    def test_half_overlap(self):
        iou = PositionValidator._compute_iou((0, 0, 10, 10), (5, 0, 15, 10))
        # Intersection: 5*10=50, Union: 100+100-50=150
        assert iou == pytest.approx(50 / 150, abs=0.01)

    def test_zero_area(self):
        assert PositionValidator._compute_iou((5, 5, 5, 5), (0, 0, 10, 10)) == 0.0


class TestPointToRectDistance:
    """Direct unit tests for _point_to_rect_distance."""

    def test_inside(self):
        assert PositionValidator._point_to_rect_distance(5, 5, 0, 0, 10, 10) == 0.0

    def test_on_edge(self):
        assert PositionValidator._point_to_rect_distance(0, 5, 0, 0, 10, 10) == 0.0

    def test_outside_right(self):
        assert PositionValidator._point_to_rect_distance(15, 5, 0, 0, 10, 10) == pytest.approx(5.0)

    def test_outside_corner(self):
        dist = PositionValidator._point_to_rect_distance(13, 14, 0, 0, 10, 10)
        assert dist == pytest.approx((3**2 + 4**2)**0.5)


class TestGetSummary:
    """Test PositionValidator.get_summary()."""

    def test_summary_counts(self):
        boxes = {
            "A": {"x1": 90, "y1": 90, "x2": 110, "y2": 110},
            "B": {"x1": 290, "y1": 290, "x2": 310, "y2": 310},
        }
        cfg = _make_pos_config(boxes, tolerance=5.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([
            _det("A", 100.0, 100.0),  # CORRECT
            _det("B", 500.0, 500.0),  # WRONG
            _det("C", 50.0, 50.0),    # UNEXPECTED
        ])
        summary = v.get_summary(dets)
        assert summary["total"] == 3
        assert summary["correct"] == 1
        assert summary["wrong"] == 1
        assert summary["unexpected"] == 1
        assert summary["tolerance_px"] == 5.0
        assert summary["imgsz"] == 640


class TestEvaluateStatus:
    """Test PositionValidator.evaluate_status()."""

    def test_pass_no_issues(self):
        boxes = {"A": {"x1": 90, "y1": 90, "x2": 110, "y2": 110}}
        cfg = _make_pos_config(boxes, tolerance=10.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([_det("A", 100.0, 100.0)])
        assert v.evaluate_status(dets, []) == "PASS"

    def test_fail_with_missing(self):
        boxes = {"A": {"x1": 90, "y1": 90, "x2": 110, "y2": 110}}
        cfg = _make_pos_config(boxes, tolerance=10.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([_det("A", 100.0, 100.0)])
        assert v.evaluate_status(dets, ["B"]) == "FAIL"

    def test_fail_with_wrong_position(self):
        boxes = {"A": {"x1": 90, "y1": 90, "x2": 110, "y2": 110}}
        cfg = _make_pos_config(boxes, tolerance=1.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([_det("A", 200.0, 200.0)])  # WRONG
        assert v.evaluate_status(dets, []) == "FAIL"


class TestGetImageSize:
    """Test _get_image_size fallback chain."""

    def test_from_area_config(self):
        boxes = {"W": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}}
        cfg = _make_pos_config(boxes, imgsz=1024)
        v = PositionValidator(cfg, "P", "A")
        assert v.imgsz == 1024

    def test_list_imgsz(self):
        cfg = DetectionConfig(weights="dummy.pt")
        cfg.position_config = {
            "P": {"A": {
                "enabled": True,
                "expected_boxes": {"W": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}},
                "tolerance": 5.0,
                "imgsz": [512, 512],
            }}
        }
        v = PositionValidator(cfg, "P", "A")
        assert v.imgsz == 512

    def test_fallback_to_640(self):
        cfg = DetectionConfig(weights="dummy.pt")
        cfg.position_config = {
            "P": {"A": {
                "enabled": True,
                "expected_boxes": {},
                "tolerance": 5.0,
            }}
        }
        v = PositionValidator(cfg, "P", "A")
        assert v.imgsz == 640


class TestPerClassTolerancePixelUnit:
    """Per-class tolerance with pixel unit."""

    def test_pixel_unit_per_class(self):
        boxes = {
            "W": {
                "x1": 90, "y1": 90, "x2": 110, "y2": 110,
                "tolerance": 20.0,  # 20 pixels when unit=pixel
            }
        }
        cfg = _make_pos_config(boxes, tolerance=1.0, tolerance_unit="pixel")
        v = PositionValidator(cfg, "P", "A")
        # 15px offset; per-class 20px (pixel) → CORRECT
        dets = v.validate([_det("W", 115.0, 100.0)])
        assert dets[0]["position_status"] == "CORRECT"


class TestAlignmentAwareValidation:
    def test_global_shift_is_compensated_when_two_or_more_sources_exist(self):
        boxes = {
            "A": {"x1": 90, "y1": 90, "x2": 110, "y2": 110},
            "B": {"x1": 190, "y1": 190, "x2": 210, "y2": 210},
            "C": {"x1": 290, "y1": 290, "x2": 310, "y2": 310},
        }
        cfg = _make_pos_config(
            boxes,
            tolerance=5.0,
            tolerance_unit="pixel",
            alignment={"enabled": True, "min_source_count": 2},
        )
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([
            _det("A", 80.0, 95.0),
            _det("B", 180.0, 195.0),
            _det("C", 280.0, 295.0),
        ])
        assert all(d["position_status"] == "CORRECT" for d in dets)
        assert v.last_alignment.dx == pytest.approx(-20.0)
        assert v.last_alignment.dy == pytest.approx(-5.0)
        assert dets[0]["position_offset"] == {"dx": 0.0, "dy": 0.0}
        assert dets[0]["position_offset_raw"] == {"dx": -20.0, "dy": -5.0}

    def test_local_part_shift_still_fails_after_global_alignment(self):
        boxes = {
            "A": {"x1": 90, "y1": 90, "x2": 110, "y2": 110},
            "B": {"x1": 190, "y1": 190, "x2": 210, "y2": 210},
            "C": {"x1": 290, "y1": 290, "x2": 310, "y2": 310},
        }
        cfg = _make_pos_config(
            boxes,
            tolerance=5.0,
            tolerance_unit="pixel",
            alignment={"enabled": True, "min_source_count": 2},
        )
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([
            _det("A", 80.0, 95.0),
            _det("B", 180.0, 195.0),
            _det("C", 291.0, 308.0),
        ])
        status_by_class = {det["class"]: det["position_status"] for det in dets}
        assert status_by_class["A"] == "CORRECT"
        assert status_by_class["B"] == "CORRECT"
        assert status_by_class["C"] == "WRONG"
        wrong_det = next(det for det in dets if det["class"] == "C")
        assert wrong_det["position_offset"] == {"dx": 11.0, "dy": 13.0}

    def test_single_detection_does_not_auto_align_by_default(self):
        boxes = {"A": {"x1": 90, "y1": 90, "x2": 110, "y2": 110}}
        cfg = _make_pos_config(
            boxes,
            tolerance=5.0,
            tolerance_unit="pixel",
            alignment={"enabled": True, "min_source_count": 2},
        )
        v = PositionValidator(cfg, "P", "A")
        dets = v.validate([_det("A", 80.0, 95.0)])
        assert v.last_alignment.source_count == 0
        assert dets[0]["position_status"] == "WRONG"

    def test_alignment_quality_gate_fails_when_shift_exceeds_limit(self):
        boxes = {
            "A": {"x1": 90, "y1": 90, "x2": 110, "y2": 110},
            "B": {"x1": 190, "y1": 190, "x2": 210, "y2": 210},
        }
        cfg = _make_pos_config(
            boxes,
            tolerance=30.0,
            tolerance_unit="pixel",
            alignment={
                "enabled": True,
                "min_source_count": 2,
                "quality_gate": {"enabled": True, "max_shift_px": 10.0},
            },
        )
        v = PositionValidator(cfg, "P", "A")
        v.validate([
            _det("A", 120.0, 100.0),
            _det("B", 220.0, 200.0),
        ])

        assert v.last_alignment_quality["is_ok"] is False
        assert "alignment_shift_out_of_range" in v.last_alignment_quality["issues"]

    def test_alignment_quality_gate_fails_when_sources_are_insufficient(self):
        boxes = {
            "A": {"x1": 90, "y1": 90, "x2": 110, "y2": 110},
            "B": {"x1": 190, "y1": 190, "x2": 210, "y2": 210},
        }
        cfg = _make_pos_config(
            boxes,
            tolerance=5.0,
            tolerance_unit="pixel",
            alignment={
                "enabled": True,
                "min_source_count": 2,
                "quality_gate": {"enabled": True, "max_shift_px": 20.0},
            },
        )
        v = PositionValidator(cfg, "P", "A")
        v.validate([_det("A", 100.0, 100.0)])

        assert v.last_alignment_quality["is_ok"] is False
        assert "insufficient_alignment_sources" in v.last_alignment_quality["issues"]


class TestSequenceCheckStep:
    def test_run_pass_l2r(self, mock_env, base_context):
        base_context.result["detections"] = [
            {"class": "A", "bbox": [10, 0, 20, 0]},
            {"class": "B", "bbox": [30, 0, 40, 0]},
        ]
        step = SequenceCheckStep(mock_env.logger, base_context.product, base_context.area,
                                 options={"expected": ["A", "B"]})
        step.run(base_context)
        assert base_context.status == "PASS"

    def test_run_fail_order(self, mock_env, base_context):
        base_context.result["detections"] = [
            {"class": "B", "bbox": [10, 0, 20, 0]},
            {"class": "A", "bbox": [30, 0, 40, 0]},
        ]
        step = SequenceCheckStep(mock_env.logger, base_context.product, base_context.area,
                                 options={"expected": ["A", "B"]})
        step.run(base_context)
        assert base_context.status == "DETECTION_FAIL"

    def test_run_fail_length(self, mock_env, base_context):
        base_context.result["detections"] = [
            {"class": "A", "bbox": [10, 0, 20, 0]},
        ]
        step = SequenceCheckStep(mock_env.logger, base_context.product, base_context.area,
                                 options={"expected": ["A", "B"]})
        step.run(base_context)
        assert base_context.status == "DETECTION_FAIL"
        assert base_context.result["sequence_check"]["reason"] == "length_mismatch"
