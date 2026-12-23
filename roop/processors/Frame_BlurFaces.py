"""Frame_BlurFaces -- local face blur / mosaic (PrivateFrame-style redaction).

Detects faces with the YOLOv8n-Face detector and blurs or pixelates each
detected bbox, leaving the rest of the frame untouched.  This is the
consent-adjacent counterpart to the swap: redact non-consenting faces
instead of replacing them.  No extra model is needed -- it reuses the
yoloface_8n.onnx detector already shipped.

Unlike the swap path, this runs as a standalone frame processor (select it
in the Extras tab); it never touches source/target identity embeddings.
"""

import cv2
import numpy as np

from roop.typing import Frame


class Frame_BlurFaces:
    plugin_options: dict = None

    processorname = "face_blur"
    type = "frame_filter"

    # Padding around each bbox, as a fraction of its larger side, so the
    # blur covers the full head (hairline, chin, jaw) rather than the tight
    # detector box.
    PAD_FRACTION = 0.25
    BLUR_SIGMA = 25.0
    MOSAIC_CELL = 12

    def Initialize(self, plugin_options: dict):
        self.plugin_options = plugin_options or {}

    def Run(self, temp_frame: Frame) -> Frame:
        mode = self.plugin_options.get("subtype", "blur")
        from roop.face_detector import get_yolo_detector

        faces = get_yolo_detector().detect(
            temp_frame, need_recognition=False, need_landmarks_106=False
        )
        if not faces:
            return temp_frame

        result = temp_frame.copy()
        h, w = result.shape[:2]
        for face in faces:
            if face.bbox is None:
                continue
            x1, y1, x2, y2 = face.bbox.astype(int)
            bw, bh = x2 - x1, y2 - y1
            pad = int(max(bw, bh) * self.PAD_FRACTION)
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)
            if x2 <= x1 or y2 <= y1:
                continue
            roi = result[y1:y2, x1:x2]
            if mode == "mosaic":
                result[y1:y2, x1:x2] = self._mosaic(roi, self.MOSAIC_CELL)
            else:
                result[y1:y2, x1:x2] = cv2.GaussianBlur(
                    roi, (0, 0), self.BLUR_SIGMA
                )
        return result

    @staticmethod
    def _mosaic(roi: np.ndarray, cell: int = 12) -> np.ndarray:
        """Pixelate *roi* by downscaling to ~cell-sized blocks and back up."""
        h, w = roi.shape[:2]
        sw, sh = max(1, w // cell), max(1, h // cell)
        small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    def Release(self):
        self.plugin_options = None
