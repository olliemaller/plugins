from __future__ import annotations

from dataclasses import dataclass

from camera_ui_ml import Normalize

# flipped to True by the legacy sibling plugin's sync script
LEGACY_RUNTIME = False

model_version = "v1"

_MODELS_HOST = "https://models.cameraui.com"
MODEL_BASE_URL = f"{_MODELS_HOST}/{model_version}/onnx"
MODEL_LFS_URL = MODEL_BASE_URL

OBJECT_MODELS: dict[str, int] = {
    "yolo-v9-t-320": 320,
    "yolo-v9-s-320": 320,
    "yolo-v9-m-320": 320,
    "yolo-v9-c-320": 320,
}

FACE_DETECTOR_MODELS: dict[str, int] = {
    "yolo-v9-t-320-faces": 320,
    "yolo-v9-s-320-faces": 320,
    "yolo-v9-m-320-faces": 320,
    "yolo-v9-t-640-faces": 640,
    "yolo-v9-s-640-faces": 640,
    "yolo-v9-m-640-faces": 640,
}

LPD_DETECTOR_MODELS: dict[str, int] = {
    "yolo-v9-t-256-license-plates": 256,
    "yolo-v9-t-384-license-plates": 384,
    "yolo-v9-t-416-license-plates": 416,
    "yolo-v9-t-512-license-plates": 512,
    "yolo-v9-t-640-license-plates": 640,
    "yolo-v9-s-608-license-plates": 608,
}

CLIP_VISION_MODELS: dict[str, int] = {
    "clip-vit-base-patch32-vision": 224,
    "clip-vit-base-patch32-datacomp-vision": 224,
}

CLIP_TEXT_MODELS: dict[str, int] = {
    "clip-vit-base-patch32-text": 77,
    "clip-vit-base-patch32-datacomp-text": 77,
}


@dataclass(frozen=True)
class FaceEmbedderSpec:
    model: str
    size: int
    normalize: Normalize
    aligned: bool


# the key names the vector space enrolled faces are stored under, it changes with the crop too
FACE_EMBEDDERS: dict[str, FaceEmbedderSpec] = {
    "facenet-inceptionresnetv1-512-padded": FaceEmbedderSpec(
        "facenet-inceptionresnetv1-512", 160, "facenet", False
    ),
    "arcface-r100-512-aligned": FaceEmbedderSpec("arcface-r100-512", 112, "arcface", True),
}

FACE_EMBEDDER_MODELS: list[str] = list(FACE_EMBEDDERS)

FACE_LANDMARK_MODEL = "yunet-256-face-landmarks"
FACE_LANDMARK_INPUT_SIZE = 256

FACE_EMBEDDER_CROP_SIZE = 256

PERSON_EMBEDDER_MODEL = "person-reid-256"
PERSON_EMBEDDER_WIDTH = 128
PERSON_EMBEDDER_HEIGHT = 256

SEGMENTATION_MODELS: dict[str, int] = {
    "yolo-v9-t-320-seg": 320,
}

OCR_MODELS: list[str] = [
    "cct-xs-v2-global",
    "cct-s-v2-global",
]

DEFAULT_OBJECT_MODEL = "yolo-v9-s-320"

DEFAULT_FACE_DETECTOR = "yolo-v9-s-320-faces"
DEFAULT_FACE_EMBEDDER = "arcface-r100-512-aligned"

DEFAULT_SEGMENTATION_MODEL = "yolo-v9-t-320-seg"

DEFAULT_LPD_DETECTOR = "yolo-v9-t-384-license-plates"
DEFAULT_OCR = "cct-xs-v2-global"

DEFAULT_CLIP_VISION = "clip-vit-base-patch32-vision"
DEFAULT_CLIP_TEXT = "clip-vit-base-patch32-text"
DEFAULT_CLIP_EMBEDDER = "clip-vit-base-patch32"

OCR_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
OCR_PAD_CHAR = "_"
OCR_MAX_SLOTS = 10
OCR_INPUT_WIDTH = 128
OCR_INPUT_HEIGHT = 64

CLIP_EMBEDDING_DIM = 512

# auto means CUDA on Linux/Windows x86_64, tensorrt builds and caches an engine on first run
EXECUTION_PROVIDERS = ["auto", "cpu", "cuda", "tensorrt"]
DEFAULT_EXECUTION_PROVIDER = "auto"

DEFAULT_OPTION = "default"

# Models that can be kept on the CPU to leave GPU memory for detection ("Keep on CPU" setting).
# Only models that run now and then (a search, a face or person to recognise, a plate to read, a click
# to outline) are offered: the object, face and plate detectors run on every frame and stay accelerated.
CPU_OFFLOAD_ROLES: list[str] = [
    "clip-text",
    "face-embedder",
    "person-embedder",
    "segmenter",
    "plate-ocr",
]


def offload_role(model_name: str) -> str | None:
    if model_name in CLIP_TEXT_MODELS:
        return "clip-text"
    if model_name in {spec.model for spec in FACE_EMBEDDERS.values()}:
        return "face-embedder"
    if model_name == PERSON_EMBEDDER_MODEL:
        return "person-embedder"
    if model_name in SEGMENTATION_MODELS:
        return "segmenter"
    if model_name in OCR_MODELS:
        return "plate-ocr"
    return None


def resolve_model(name: str | None, fallback: str) -> str:
    return fallback if not name or name == DEFAULT_OPTION else name


def clip_family(vision_model: str) -> str:
    return vision_model.removesuffix("-vision")


CLIP_SCORE_BANDS: dict[str, list[float]] = {
    "clip-vit-base-patch32": [0.15, 0.38],
    "clip-vit-base-patch32-datacomp": [0.10, 0.26],
}


def clip_score_band(family: str) -> list[float]:
    return CLIP_SCORE_BANDS.get(family, CLIP_SCORE_BANDS["clip-vit-base-patch32"])


def clip_text_for(vision_model: str) -> str:
    return f"{clip_family(vision_model)}-text"
