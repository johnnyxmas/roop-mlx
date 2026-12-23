"""FaceSwapFaceFusion -- MLX backend.

Handles the FaceFusion swappers: HyperSwap 1a/1b/1c_256 and AlphaFace 256
(arXiv 2601.16429).  Unlike InsightFace inswapper, both take an ArcFace
vector directly (no emap projection) and return the swapped face plus a
blend mask (the mask is not used by the caller).

Both are fed the unit-norm embedding, so one swapper-weight slider position
means the same thing across every swap model.  AlphaFace L2-normalises its
source internally (verified on the shipped weights: bit-identical for a 2x
scaled vector, raw vs unit-norm within 1.7e-5), so the unit-vs-raw source
choice cannot change the swap itself -- only the blend-space the weight
lives in.

FaceFusion 3.10.0 (Dec 2026) "corrected" its own AlphaFace swapper weight
by feeding the raw ArcFace vector and blending the raw target (alphaface is
deliberately absent from its target-normalisation list in
balance_source_embedding), which makes the weight live upstream too.  This
port predates that fix and keeps the unit-norm blend instead: a +-0.35
shift against a norm-450 raw vector is a rounding error that AlphaFace's
internal L2-norm then erases (0.0006 output delta, measured), whereas the
same shift against a unit-norm vector is a real identity move (0.23).  Both
are "live"; they differ quantitatively.  Keeping unit-norm matches how
hyperswap and inswapper are fed here, so the slider stays consistent across
models rather than matching upstream's raw-space curve for AlphaFace alone.

Both share arcface_128 alignment at 256px; their pixel normalisation
differs and lives in ProcessMgr.prepare_crop_frame (AlphaFace uses
inswapper's plain [0,1] scaling, HyperSwap the +-1 range).
"""

import os

import numpy as np

from roop.face_util import balance_source_embedding
from roop.typing import Face, Frame
from roop.utilities import resolve_relative_path


class FaceSwapFaceFusion:
    plugin_options: dict = None
    swap_type: str = None

    processorname = "faceswap_ff"
    type = "swap"

    FACE_SWAPPER_MODELS = {
        "HyperSwap 1A": {
            "file": "hyperswap_1a_256.onnx",
            "url": "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx",
            "crossface": None,
            "crossface_url": None,
            "swap_type": "hyperswap",
            "size": 256,
        },
        "HyperSwap 1B": {
            "file": "hyperswap_1b_256.onnx",
            "url": "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1b_256.onnx",
            "crossface": None,
            "crossface_url": None,
            "swap_type": "hyperswap",
            "size": 256,
        },
        "HyperSwap 1C": {
            "file": "hyperswap_1c_256.onnx",
            "url": "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1c_256.onnx",
            "crossface": None,
            "crossface_url": None,
            "swap_type": "hyperswap",
            "size": 256,
        },
        "AlphaFace 256": {
            "file": "alphaface_256.onnx",
            "url": "https://huggingface.co/facefusion/models-3.9.0/resolve/main/alphaface_256.onnx",
            "crossface": None,
            "crossface_url": None,
            "swap_type": "alphaface",
            "size": 256,
        },
    }

    def Initialize(self, plugin_options: dict):
        if self.plugin_options is not None:
            if self.plugin_options.get("modelname") != plugin_options.get("modelname"):
                self.Release()

        self.plugin_options = plugin_options

        if getattr(self, "_session", None) is not None:
            return

        from roop.inference import create_session

        modelname = plugin_options.get("modelname", "HyperSwap 1B")
        config = self.FACE_SWAPPER_MODELS[modelname]
        self.swap_type = config["swap_type"]

        model_path = resolve_relative_path("../models/" + config["file"])
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Swap model not found: {model_path}")

        self._session = create_session(model_path)
        self._output_name = self._session.get_outputs()[0].name

    def Run(self, source_faceset, target_face: Face, temp_frame: Frame) -> Frame:
        if hasattr(source_faceset, "faces") and source_faceset.faces:
            source_face = source_faceset.faces[0]
        else:
            source_face = source_faceset

        source = source_face.normed_embedding.reshape(1, -1).astype(np.float32)
        source = balance_source_embedding(
            source,
            getattr(target_face, "embedding", None),
            self.plugin_options.get("swapper_weight", 0.5),
        ).astype(np.float32)

        result = self._session.run(
            [self._output_name],
            {"source": source, "target": np.ascontiguousarray(temp_frame)},
        )
        return result[0]

    def Release(self):
        self._session = None
