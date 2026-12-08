"""The model descriptions and training-data notes of the manifest, marked for translation.

`tests/ui/test_model_texts.py` checks that every such text in the manifest is listed here exactly."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QT_TRANSLATE_NOOP

# fmt: off
_TEXTS = (
    QT_TRANSLATE_NOOP("Models", "RTMDet-m person detector (640x640), ONNX with baked-in NMS, from OpenMMLab mmpose."),
    QT_TRANSLATE_NOOP("Models", "The code and weights are released under Apache-2.0. The weights were trained on the COCO and Objects365 person images, which carry their own terms that are not stated on the model page."),
    QT_TRANSLATE_NOOP("Models", "RTMW-l whole-body pose (133 keypoints, 256x192 input), ONNX, from OpenMMLab mmpose."),
    QT_TRANSLATE_NOOP("Models", "The code and weights are released under Apache-2.0. The weights were trained on a mix of public pose datasets (COCO-WholeBody, Halpe, UBody and others), which carry their own terms that are not stated on the model page."),
    QT_TRANSLATE_NOOP("Models", "Meta Momentum Human Rig (MHR) body model, level of detail 1, as TorchScript with pose correctives, from the MHR v1.2.2 release."),
    QT_TRANSLATE_NOOP("Models", "Released under Apache-2.0 by Meta. The MHR repository describes how the body model was built."),
    QT_TRANSLATE_NOOP("Models", "The SAM 3D Body inference code (the sam_3d_body package) from facebookresearch/sam-3d-body at commit b5c765a0d89d789985e186d396315e7590887b94."),
    QT_TRANSLATE_NOOP("Models", "Code only; no weights. The SAM License permits commercial use and redistribution with conditions."),
    QT_TRANSLATE_NOOP("Models", "SAM 3D Body ViT-H weights and model configuration from the gated Hugging Face repository facebook/sam-3d-body-vith at revision f7f4ba4f67739e297f291639afb7c59041745367."),
    QT_TRANSLATE_NOOP("Models", "Weights released by Meta under the SAM License, which permits commercial use and redistribution with conditions. Access is gated: each user requests it with their own Hugging Face account."),
)
# fmt: on


def translated(text: str) -> str:
    """`text` from the manifest in the interface language, or itself when it has no translation."""
    return QCoreApplication.translate("Models", text)
