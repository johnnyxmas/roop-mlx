"""Frame_BlurFaces: face blur/mosaic redaction processor (no model needed).

The detector is monkeypatched out; these tests cover the processor's own
math (bbox padding, blur vs mosaic, untouched-region preservation).
"""

import numpy as np
import pytest

import roop.face_detector as fd


class _FakeFace:
    def __init__(self, bbox):
        self.bbox = bbox


class _FakeDetector:
    def __init__(self, faces):
        self.faces = faces

    def detect(self, frame, **kwargs):
        return self.faces


@pytest.fixture()
def noisy_frame():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (200, 200, 3), dtype=np.uint8)


@pytest.fixture()
def single_face_detector():
    return _FakeDetector(
        [_FakeFace(np.array([40, 40, 100, 100], dtype=np.float32))]
    )


def test_mosaic_preserves_shape_and_flattens(noisy_frame):
    from roop.processors.Frame_BlurFaces import Frame_BlurFaces

    roi = noisy_frame[40:100, 40:100]
    out = Frame_BlurFaces._mosaic(roi, cell=8)
    assert out.shape == roi.shape
    assert out.std() < roi.std()


def test_run_blur_reduces_region_variance(monkeypatch, noisy_frame, single_face_detector):
    from roop.processors.Frame_BlurFaces import Frame_BlurFaces

    monkeypatch.setattr(fd, "get_yolo_detector", lambda: single_face_detector)
    proc = Frame_BlurFaces()
    proc.Initialize({"subtype": "blur"})
    out = proc.Run(noisy_frame)

    assert out[50:90, 50:90].std() < noisy_frame[50:90, 50:90].std()
    # Corners lie outside the bbox + padding and must be untouched.
    assert np.array_equal(out[:20, :20], noisy_frame[:20, :20])


def test_run_mosaic_pixelates_region(monkeypatch, noisy_frame, single_face_detector):
    from roop.processors.Frame_BlurFaces import Frame_BlurFaces

    monkeypatch.setattr(fd, "get_yolo_detector", lambda: single_face_detector)
    proc = Frame_BlurFaces()
    proc.Initialize({"subtype": "mosaic"})
    out = proc.Run(noisy_frame)

    roi = out[50:90, 50:90]
    assert len(np.unique(roi)) < len(np.unique(noisy_frame[50:90, 50:90]))


def test_run_no_faces_returns_frame_unchanged(monkeypatch, noisy_frame):
    from roop.processors.Frame_BlurFaces import Frame_BlurFaces

    monkeypatch.setattr(fd, "get_yolo_detector", lambda: _FakeDetector(None))
    proc = Frame_BlurFaces()
    proc.Initialize({"subtype": "blur"})
    out = proc.Run(noisy_frame)
    assert np.array_equal(out, noisy_frame)
