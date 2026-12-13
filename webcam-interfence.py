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
        help="Trained classifier file, e.g. model_output/dinov2-base-unfreeze0/classifier_dinov2-base-unfreeze0.pt",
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
            normalisation_standard_deviation=payload["normalisation_standard_deviation"],
        )


@dataclass(frozen=True)
class LoadedClassifier:
    classifier: object
    evaluation_transform: object
    class_names: list[str]
    run_name: str


def load_classifier(model_path: str, device) -> LoadedClassifier:
    import torch
    import torch.nn as nn
    from PIL import Image
    from torchvision.transforms import v2
    from transformers import AutoConfig, AutoModel

    class Classifier(nn.Module):
        def __init__(self, backbone: nn.Module, number_of_classes: int) -> None:
            super().__init__()
            self.backbone = backbone
            self.number_of_tokens_before_patches = 1 + getattr(backbone.config, "num_register_tokens", 0)
            feature_size = 2 * backbone.config.hidden_size
            self.head = nn.Sequential(nn.LayerNorm(feature_size), nn.Dropout(0.2), nn.Linear(feature_size, number_of_classes))

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            backbone_output = self.backbone(pixel_values=images)
            patch_tokens = backbone_output.last_hidden_state[:, self.number_of_tokens_before_patches:]
            features = torch.cat([backbone_output.pooler_output, patch_tokens.mean(dim=1)], dim=1)
            return self.head(features)

    class PadToSquare:
        def __call__(self, image: Image.Image) -> Image.Image:
            width, height = image.size
            side = max(width, height)
            square_canvas = Image.new("RGB", (side, side), (255, 255, 255))
            square_canvas.paste(image, ((side - width) // 2, (side - height) // 2))
            return square_canvas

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
        backbone_config = AutoConfig.for_model(backbone_config_values.pop("model_type"), **backbone_config_values)
    else:
        try:
            backbone_config = AutoConfig.from_pretrained(hugging_face_model_id, local_files_only=True)
        except OSError as error:
            raise SystemExit(
                f"{model_path} doesn't contain the backbone config and {hugging_face_model_id} isn't in the local "
                f"Hugging Face cache. Re-save the model with the current notebook, or run once with network access "
                f"after removing HF_HUB_OFFLINE from this script."
            ) from error

    backbone = AutoModel.from_config(backbone_config)
    classifier = Classifier(backbone, len(artifact.class_names))
    classifier.load_state_dict(artifact.state_dict)
    classifier.to(device).eval()
    evaluation_transform = make_evaluation_transform(
        configuration.image_size, artifact.normalisation_mean, artifact.normalisation_standard_deviation
    )
    logger.info(
        f"Loaded {configuration.run_name} ({hugging_face_model_id}, {len(artifact.class_names)} classes) on {device}"
    )
    return LoadedClassifier(
        classifier=classifier,
        evaluation_transform=evaluation_transform,
        class_names=artifact.class_names,
        run_name=configuration.run_name,
    )


def list_camera_devices(probe_limit: int) -> list[int]:
    try:
        import cv2
    except ImportError as error:
        raise SystemExit("opencv-python is required for webcam inference. Install requirements.txt first.") from error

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
    device,
    number_of_guesses: int,
) -> list[tuple[str, float]]:
    import cv2
    import torch
    import torch.nn.functional as functional
    from PIL import Image

    rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image_tensor = loaded.evaluation_transform(Image.fromarray(rgb_frame)).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = functional.softmax(loaded.classifier(image_tensor), dim=1)[0].cpu()
    top_probabilities, top_class_ids = probabilities.topk(min(number_of_guesses, len(loaded.class_names)))
    return [
        (loaded.class_names[class_id], float(probability))
        for probability, class_id in zip(top_probabilities, top_class_ids)
    ]


def draw_overlay(frame_bgr, guesses: list[tuple[str, float]], inference_milliseconds: float) -> None:
    import cv2

    y = 28
    cv2.putText(frame_bgr, "Press q or ESC to quit", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)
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
        cv2.putText(frame_bgr, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.putText(frame_bgr, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (70, 255, 70), 2, cv2.LINE_AA)


def run_webcam_inference(arguments: ArgParseArguments) -> None:
    try:
        import cv2
    except ImportError as error:
        raise SystemExit("opencv-python is required for webcam inference. Install requirements.txt first.") from error

    if arguments.model is None:
        raise SystemExit("--model is required for realtime inference.")
    if not os.path.isfile(arguments.model):
        raise SystemExit(f"Model file not found: {arguments.model}")

    set_runtime_environment()
    device = choose_device(arguments.device)
    loaded = load_classifier(arguments.model, device)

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
            guesses = predict_frame_classes(frame_bgr, loaded, device, arguments.number_of_guesses)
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
                f"{camera_index}, use with --camera-device {camera_index}" for camera_index in available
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
