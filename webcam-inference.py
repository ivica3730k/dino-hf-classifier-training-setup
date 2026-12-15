import argparse
from dataclasses import dataclass
import logging
import os
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(module)s:%(lineno)d - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


@dataclass(frozen=True)
class ArgParseArguments:
    model: str | None
    camera_device: int
    camera_device_list_all: bool
    camera_device_probe_limit: int
    number_of_guesses: int
    device: str


def parse_arguments() -> ArgParseArguments:
    parser = argparse.ArgumentParser(
        description="Run realtime webcam inference with a classifier trained by dino-classifier-training.ipynb."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Trained classifier: a .pt file from the notebook or an exported .onnx file (float32 or int8), "
        "e.g. model_output/dinov2-base-unfreeze0/classifier_dinov2-base-unfreeze0.pt",
    )
    parser.add_argument(
        "--camera-device",
        type=int,
        default=0,
        help="Camera device index to use for realtime inference.",
    )
    parser.add_argument(
        "--camera-device-list-all",
        action="store_true",
        help="List all camera device indices that can be opened.",
    )
    parser.add_argument(
        "--camera-device-probe-limit",
        type=int,
        default=16,
        help="Highest number of camera indices to probe when listing devices (starting from 0).",
    )
    parser.add_argument(
        "--number_of_guesses",
        type=int,
        default=3,
        help="How many of the most likely classes to show per frame.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "mps", "cuda", "cpu"],
        help="Where to run the model.",
    )
    args = parser.parse_args()
    if not args.camera_device_list_all and not args.model:
        parser.error("--model is required unless --camera-device-list-all is used.")
    if args.number_of_guesses <= 0:
        parser.error("--number_of_guesses must be >= 1.")
    if args.camera_device_probe_limit <= 0:
        parser.error("--camera-device-probe-limit must be >= 1.")
    return ArgParseArguments(
        model=args.model,
        camera_device=args.camera_device,
        camera_device_list_all=args.camera_device_list_all,
        camera_device_probe_limit=args.camera_device_probe_limit,
        number_of_guesses=args.number_of_guesses,
        device=args.device,
    )


def set_runtime_environment() -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def choose_device(requested_device: str):
    import torch

    if requested_device != "auto":
        return torch.device(requested_device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def choose_onnx_providers(requested_device: str) -> list[str]:
    # ONNX Runtime's name for each --device; the CPU always comes last, for any operation the device can't run
    import onnxruntime

    available_providers = onnxruntime.get_available_providers()
    device_name = requested_device.split(":")[0]
    if device_name == "auto":
        # the Mac's CoreML provider is only used when asked for (--device mps): it doesn't support every operation
        return [
            provider
            for provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if provider in available_providers
        ]
    provider_of_device = {
        "cuda": "CUDAExecutionProvider",
        "mps": "CoreMLExecutionProvider",
        "cpu": "CPUExecutionProvider",
    }
    wanted_provider = provider_of_device[device_name]
    if wanted_provider not in available_providers:
        raise SystemExit(
            f"--device {device_name} needs ONNX Runtime's {wanted_provider}, which this onnxruntime install doesn't have "
            f"(available: {', '.join(available_providers)})."
        )
    return (
        [wanted_provider]
        if wanted_provider == "CPUExecutionProvider"
        else [wanted_provider, "CPUExecutionProvider"]
    )


@dataclass(frozen=True)
class ModelConfiguration:
    run_name: str
    hugging_face_model_id: str
    image_size: int

    @staticmethod
    def from_dict(values: dict) -> "ModelConfiguration":
        return ModelConfiguration(
            run_name=values["run_name"],
            hugging_face_model_id=values["hugging_face_model_id"],
            image_size=values["image_size"],
        )


@dataclass(frozen=True)
class SavedClassifierArtifact:
    state_dict: dict
    class_names: list[str]
    configuration: ModelConfiguration
    backbone_config: dict | None
    normalisation_mean: list[float]
    normalisation_standard_deviation: list[float]

    @staticmethod
    def from_payload(payload: dict) -> "SavedClassifierArtifact":
        return SavedClassifierArtifact(
            state_dict=payload["state_dict"],
            class_names=payload["class_names"],
            configuration=ModelConfiguration.from_dict(payload["configuration"]),
            backbone_config=payload.get("backbone_config"),
            normalisation_mean=payload["normalisation_mean"],
            normalisation_standard_deviation=payload[
                "normalisation_standard_deviation"
            ],
        )


@dataclass(frozen=True)
class OnnxModelSettings:
    class_names: list[str]
    image_size: int
    normalisation_mean: list[float]
    normalisation_standard_deviation: list[float]
    run_name: str


@dataclass(frozen=True)
class LoadedClassifier:
    model_format: str  # "pytorch" (.pt) or "onnx" (.onnx)
    classifier: object  # torch module, or onnxruntime InferenceSession
    evaluation_transform: (
        object  # torchvision transform, or a numpy preparation function
    )
    class_names: list[str]
    run_name: str
    device: object  # torch.device for .pt, the ONNX Runtime provider in use for .onnx

    def predict_top_guesses(
        self, rgb_image, number_of_guesses: int
    ) -> list[tuple[str, float]]:
        import numpy as np

        if self.model_format == "pytorch":
            import torch

            image_tensor = (
                self.evaluation_transform(rgb_image).unsqueeze(0).to(self.device)
            )
            with torch.no_grad():
                logits = self.classifier(image_tensor)[0].float().cpu().numpy()
        else:
            input_name = self.classifier.get_inputs()[0].name
            logits = self.classifier.run(
                None, {input_name: self.evaluation_transform(rgb_image)}
            )[0][0]

        # softmax: raw scores to probabilities that add up to 1 (minus the largest keeps exp from overflowing)
        exponentials = np.exp(logits - logits.max())
        probabilities = exponentials / exponentials.sum()
        top_class_ids = np.argsort(-probabilities)[
            : min(number_of_guesses, len(self.class_names))
        ]
        return [
            (self.class_names[class_id], float(probabilities[class_id]))
            for class_id in top_class_ids
        ]


def pad_to_square(image):
    # white padding (most product photos are on white), so resizing never cuts off part of the board
    from PIL import Image

    width, height = image.size
    side = max(width, height)
    square_canvas = Image.new("RGB", (side, side), (255, 255, 255))
    square_canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return square_canvas


def load_classifier(model_path: str, requested_device) -> LoadedClassifier:
    # requested_device: "auto", "mps", "cuda", "cpu" (or a torch.device)
    extension = os.path.splitext(model_path)[1].lower()
    if extension in (".pt", ".pth"):
        return load_pytorch_classifier(model_path, choose_device(str(requested_device)))
    if extension == ".onnx":
        return load_onnx_classifier(model_path, str(requested_device))
    raise SystemExit(
        f"Unknown model file type {extension!r}: use a .pt file from the notebook or an exported .onnx file."
    )


def load_pytorch_classifier(model_path: str, device) -> LoadedClassifier:
    import torch
    import torch.nn as nn
    from torchvision.transforms import v2
    from transformers import AutoConfig, AutoModel

    class Classifier(nn.Module):
        def __init__(self, backbone: nn.Module, number_of_classes: int) -> None:
            super().__init__()
            self.backbone = backbone
            self.number_of_tokens_before_patches = 1 + getattr(
                backbone.config, "num_register_tokens", 0
            )
            feature_size = 2 * backbone.config.hidden_size
            self.head = nn.Sequential(
                nn.LayerNorm(feature_size),
                nn.Dropout(0.2),
                nn.Linear(feature_size, number_of_classes),
            )

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            backbone_output = self.backbone(pixel_values=images)
            patch_tokens = backbone_output.last_hidden_state[
                :, self.number_of_tokens_before_patches :
            ]
            features = torch.cat(
                [backbone_output.pooler_output, patch_tokens.mean(dim=1)], dim=1
            )
            return self.head(features)

    class PadToSquare:
        def __call__(self, image):
            return pad_to_square(image)

    def make_evaluation_transform(
        image_size: int,
        normalisation_mean: list[float],
        normalisation_standard_deviation: list[float],
    ) -> v2.Compose:
        return v2.Compose(
            [
                PadToSquare(),
                v2.ToImage(),
                v2.Resize((image_size, image_size), antialias=True),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(normalisation_mean, normalisation_standard_deviation),
            ]
        )

    payload = torch.load(model_path, map_location="cpu", weights_only=False)
    artifact = SavedClassifierArtifact.from_payload(payload)
    configuration = artifact.configuration
    hugging_face_model_id = configuration.hugging_face_model_id

    if artifact.backbone_config is not None:
        backbone_config_values = dict(artifact.backbone_config)
        backbone_config = AutoConfig.for_model(
            backbone_config_values.pop("model_type"), **backbone_config_values
        )
    else:
        raise SystemExit(
            f"{model_path} doesn't contain embedded backbone_config. "
            "This script is strict offline and only supports artifacts saved with backbone_config included. "
            "Re-save the model with the current notebook."
        )

    try:
        from transformers.initialization import no_init_weights
    except ImportError:  # older transformers versions keep it here
        from transformers.modeling_utils import no_init_weights

    with no_init_weights():  # skip filling the weights with random numbers: load_state_dict below replaces every one
        backbone = AutoModel.from_config(backbone_config)
    classifier = Classifier(backbone, len(artifact.class_names))
    classifier.load_state_dict(artifact.state_dict)
    classifier.to(device).eval()
    evaluation_transform = make_evaluation_transform(
        configuration.image_size,
        artifact.normalisation_mean,
        artifact.normalisation_standard_deviation,
    )
    logger.info(
        f"Loaded {configuration.run_name} ({hugging_face_model_id}, {len(artifact.class_names)} classes) on {device}"
    )
    return LoadedClassifier(
        model_format="pytorch",
        classifier=classifier,
        evaluation_transform=evaluation_transform,
        class_names=artifact.class_names,
        run_name=configuration.run_name,
        device=device,
    )


def read_onnx_model_settings(session, model_path: str) -> OnnxModelSettings:
    # class names and image settings: from the file's metadata (quantize-model.ipynb), or from the
    # <model>.txt next to it (export_onnx.py: image size, means, standard deviations, then one class per line)
    metadata = session.get_modelmeta().custom_metadata_map
    file_run_name = os.path.splitext(os.path.basename(model_path))[0]
    if "class_names" in metadata:
        return OnnxModelSettings(
            class_names=metadata["class_names"].split("\n"),
            image_size=int(metadata["image_size"]),
            normalisation_mean=[float(value) for value in metadata["mean"].split()],
            normalisation_standard_deviation=[
                float(value) for value in metadata["std"].split()
            ],
            run_name=metadata.get("run_name", file_run_name),
        )
    settings_path = os.path.splitext(model_path)[0] + ".txt"
    if os.path.isfile(settings_path):
        with open(settings_path, encoding="utf-8") as settings_file:
            lines = settings_file.read().splitlines()
        return OnnxModelSettings(
            class_names=[line for line in lines[3:] if line],
            image_size=int(lines[0]),
            normalisation_mean=[float(value) for value in lines[1].split()],
            normalisation_standard_deviation=[
                float(value) for value in lines[2].split()
            ],
            run_name=file_run_name,
        )
    raise SystemExit(
        f"{model_path} has no class names in its metadata and there's no {settings_path} next to it. "
        "Export it with quantize-model.ipynb or export_onnx.py."
    )


def make_numpy_evaluation_transform(
    image_size: int,
    normalisation_mean: list[float],
    normalisation_standard_deviation: list[float],
):
    # the same steps as the torchvision transform, with PIL and numpy only (no torch needed for .onnx)
    import numpy as np
    from PIL import Image

    mean_array = np.array(normalisation_mean, dtype=np.float32)
    standard_deviation_array = np.array(
        normalisation_standard_deviation, dtype=np.float32
    )

    def prepare_image(rgb_image):
        resized = pad_to_square(rgb_image).resize(
            (image_size, image_size), Image.Resampling.BILINEAR
        )
        pixel_values = (
            np.asarray(resized, dtype=np.float32) / 255.0 - mean_array
        ) / standard_deviation_array
        return pixel_values.transpose(2, 0, 1)[
            np.newaxis
        ]  # height, width, channels -> 1, channels, height, width

    return prepare_image


def load_onnx_classifier(model_path: str, requested_device: str) -> LoadedClassifier:
    try:
        import onnxruntime
    except ImportError as error:
        raise SystemExit(
            "onnxruntime is required for .onnx models: pip install onnxruntime"
        ) from error

    session = onnxruntime.InferenceSession(
        model_path, providers=choose_onnx_providers(requested_device)
    )
    settings = read_onnx_model_settings(session, model_path)
    number_of_outputs = session.get_outputs()[0].shape[-1]
    if isinstance(number_of_outputs, int) and number_of_outputs != len(
        settings.class_names
    ):
        raise SystemExit(
            f"{model_path} outputs {number_of_outputs} classes but its settings list {len(settings.class_names)} class names."
        )
    provider_in_use = session.get_providers()[0]
    logger.info(
        f"Loaded {settings.run_name} (ONNX, {len(settings.class_names)} classes) on {provider_in_use}"
    )
    return LoadedClassifier(
        model_format="onnx",
        classifier=session,
        evaluation_transform=make_numpy_evaluation_transform(
            settings.image_size,
            settings.normalisation_mean,
            settings.normalisation_standard_deviation,
        ),
        class_names=settings.class_names,
        run_name=settings.run_name,
        device=provider_in_use,
    )


def list_camera_devices(probe_limit: int) -> list[int]:
    try:
        import cv2
    except ImportError as error:
        raise SystemExit(
            "opencv-python is required for webcam inference. Install requirements.txt first."
        ) from error

    available_devices: list[int] = []
    consecutive_misses_after_first_hit = 0
    for camera_index in range(probe_limit):
        if sys.platform == "darwin":
            capture = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
        else:
            capture = cv2.VideoCapture(camera_index)
        is_open = capture.isOpened()
        if is_open:
            ok, _frame = capture.read()
            if ok:
                available_devices.append(camera_index)
                consecutive_misses_after_first_hit = 0
            elif available_devices:
                consecutive_misses_after_first_hit += 1
        elif available_devices:
            consecutive_misses_after_first_hit += 1
        capture.release()
        if available_devices and consecutive_misses_after_first_hit >= 3:
            break
    return available_devices


def predict_frame_classes(
    frame_bgr,
    loaded: LoadedClassifier,
    number_of_guesses: int,
) -> list[tuple[str, float]]:
    import cv2
    from PIL import Image

    rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return loaded.predict_top_guesses(Image.fromarray(rgb_frame), number_of_guesses)


def draw_overlay(
    frame_bgr, guesses: list[tuple[str, float]], inference_milliseconds: float
) -> None:
    import cv2

    y = 28
    cv2.putText(
        frame_bgr,
        "Press q or ESC to quit",
        (12, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        2,
    )
    y += 28
    cv2.putText(
        frame_bgr,
        f"Inference: {inference_milliseconds:.1f} ms",
        (12, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        2,
    )
    for rank, (class_name, probability) in enumerate(guesses, start=1):
        y += 30
        text = f"{rank}. {class_name[:42]} {probability:6.1%}"
        cv2.putText(
            frame_bgr,
            text,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame_bgr,
            text,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (70, 255, 70),
            2,
            cv2.LINE_AA,
        )


def run_webcam_inference(arguments: ArgParseArguments) -> None:
    try:
        import cv2
    except ImportError as error:
        raise SystemExit(
            "opencv-python is required for webcam inference. Install requirements.txt first."
        ) from error

    if arguments.model is None:
        raise SystemExit("--model is required for realtime inference.")
    if not os.path.isfile(arguments.model):
        raise SystemExit(f"Model file not found: {arguments.model}")

    set_runtime_environment()
    loaded = load_classifier(arguments.model, arguments.device)

    if sys.platform == "darwin":
        capture = cv2.VideoCapture(arguments.camera_device, cv2.CAP_AVFOUNDATION)
    else:
        capture = cv2.VideoCapture(arguments.camera_device)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera device {arguments.camera_device}.")
    logger.info(
        f"Running realtime inference on camera {arguments.camera_device} with model {loaded.run_name}. "
        "Press q or ESC to quit."
    )

    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                logger.error("Camera frame read failed; stopping.")
                break

            start = time.perf_counter()
            guesses = predict_frame_classes(
                frame_bgr, loaded, arguments.number_of_guesses
            )
            inference_milliseconds = (time.perf_counter() - start) * 1000
            draw_overlay(frame_bgr, guesses, inference_milliseconds)

            cv2.imshow("webcam-interfence", frame_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    arguments = parse_arguments()
    if arguments.camera_device_list_all:
        available = list_camera_devices(arguments.camera_device_probe_limit)
        if available:
            formatted_devices = ", ".join(
                f"{camera_index}, use with --camera-device {camera_index}"
                for camera_index in available
            )
            print(f"Available camera devices: {formatted_devices}")
        else:
            print(
                "No camera devices found in probed range "
                f"0..{arguments.camera_device_probe_limit - 1}."
            )
        return
    run_webcam_inference(arguments)


if __name__ == "__main__":
    main()
