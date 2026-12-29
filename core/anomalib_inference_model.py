import os
import tempfile
import time

import cv2
import numpy as np

from core.anomalib_lightning_inference import initialize, lightning_inference
from core.anomalib_station_input import STATION_INPUT_FILL, station_input_transform
from core.base_model import BaseInferenceModel
from core.result_adapter import require_anomaly_score
from core.utils import ImageUtils


class AnomalibInferenceModel(BaseInferenceModel):
    """Deep-learning based anomaly detection model using the Anomalib framework.

    Detects surface defects, scratches, or foreign objects by comparing
    input images against a learned distribution of 'normal' samples.

    Attributes:
        image_utils (ImageUtils): Utility class for image transformations.
    """
    def __init__(self, config):
        super().__init__(config)
        self.image_utils = ImageUtils()
        # Reuse a stable temp file path to avoid frequent creation/deletion
        self._tmp_path = os.path.join(
            tempfile.gettempdir(), f"anomalib_infer_{os.getpid()}.jpg")
        # Why the last initialize() failed, so infer() can say it instead of
        # a bare "init failed" (the model may have been refused, spec GAP-19).
        self._init_error: str | None = None

    def initialize(self, product: str = None, area: str = None) -> bool:
        """Initializes the Anomalib model and Lightning inference engine.

        Args:
            product: The product identifier.
            area: The area/station identifier.

        Returns:
            bool: True if initialization was successful.
        """
        try:
            self.logger.logger.info(
                f"正在初始化 Anomalib 模型 (產品: {product}, 區域: {area})..."
            )
            anomalib_config = self.config.anomalib_config
            if not anomalib_config:
                raise ValueError("Anomalib 配置缺失")
            # The picture infer() hands Anomalib; a model trained on another
            # one is refused (spec GAP-19).
            initialize(
                config=anomalib_config,
                product=product,
                area=area,
                station_input=station_input_transform(self.config.imgsz),
            )
            self.is_initialized = True
            self._init_error = None
            self.logger.logger.info(
                f"Anomalib 模型初始化成功 (產品: {product}, 區域: {area})"
            )
            return True
        except Exception as e:
            self._init_error = str(e)
            self.logger.logger.error(f"Anomalib 模型初始化失敗: {str(e)}")
            return False

    def infer(
        self, image: np.ndarray, product: str, area: str, output_path: str = None
    ):
        """Runs anomaly detection on the provided image.

        Args:
            image: Raw input image (BGR).
            product: Target product identifier.
            area: Target area identifier.
            output_path: Optional path to save the resulting heatmap.

        Returns:
            dict: Standardized result with anomaly score and segmentation status.

        Raises:
            RuntimeError: If model inference or pre-processing fails.
        """
        if not self.is_initialized:
            self.initialize(product, area)
            if not self.is_initialized:
                raise RuntimeError(
                    f"Anomalib 模型初始化失敗: {self._init_error or 'unknown reason'}"
                )

        tmp_path = None
        try:
            start_time = time.time()

            processed_image = self.image_utils.letterbox(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                size=self.config.imgsz,
                fill_color=STATION_INPUT_FILL,
            )

            tmp_path = self._tmp_path
            cv2.imwrite(tmp_path, cv2.cvtColor(
                processed_image, cv2.COLOR_RGB2BGR))

            result = lightning_inference(
                tmp_path,
                thread_safe=True,
                enable_timing=True,
                product=product,
                area=area,
                output_path=output_path,
            )

            if not result:
                raise RuntimeError("Anomalib 推論未返回結果")
            if not isinstance(result, dict):
                raise RuntimeError("Anomalib 推論回傳非預期格式")
            error_msg = result.get("error")
            if error_msg:
                raise RuntimeError(error_msg)

            anomaly_score = require_anomaly_score(result.get("anomaly_score"))
            threshold = getattr(self.config, "anomalib_config", {}).get("threshold", 0.5) if getattr(self.config, "anomalib_config", None) else 0.5
            is_anomaly = anomaly_score > threshold
            status = "FAIL" if is_anomaly else "PASS"

            inference_time = time.time() - start_time

            self.logger.logger.debug(
                f"Anomalib 推理時間: {inference_time:.3f}s, 異常分數: {anomaly_score:.4f}, 圖像尺寸: {processed_image.shape}"
            )

            # Convert RGB back to BGR for the GUI which expects BGR in its display_image routine.
            out_processed = cv2.cvtColor(processed_image, cv2.COLOR_RGB2BGR)

            # Prefer the heatmap overlay (BGR) from lightning_inference if
            # available; fall back to the preprocessed input image.
            overlay = result.get("overlay_image")
            result_frame = overlay if isinstance(overlay, np.ndarray) else out_processed

            return {
                "inference_type": "anomalib",
                "status": status,
                "anomaly_score": anomaly_score,
                "is_anomaly": is_anomaly,
                "inference_time": inference_time,
                "processed_image": out_processed,
                "result_frame": result_frame,
                "annotated_path": result.get("heatmap_path", ""),
                "expected_items": [],
                "product": product,
                "area": area,
            }

        except Exception as e:
            self.logger.logger.error(f"Anomalib 推理失敗: {str(e)}")
            raise

        finally:
            try:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception as cleanup_err:
                self.logger.logger.warning(
                    f"Temp file cleanup failed: {cleanup_err}")
