import argparse
from dataclasses import dataclass
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(module)s:%(lineno)d - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


@dataclass
class ArgParseArguments:
    model: str
    images: list[str]
    number_of_guesses: int
    device: str


def parse_arguments() -> ArgParseArguments:
    # defaults values if not provided:
    # number_of_guesses: 3
    # device: "auto" (Mac GPU if available, else CUDA, else CPU)
    parser = argparse.ArgumentParser(
        description="Classify images with a classifier trained by dino-classifier-training.ipynb."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Trained classifier file, e.g. model_output/dinov2-base-unfreeze0/classifier_dinov2-base-unfreeze0.pt",
    )
    parser.add_argument("images", nargs="+", help="One or more image files to classify.")
    parser.add_argument(
        "--number_of_guesses",
        type=int,
        default=3,
        help="How many of the most likely classes to show per image.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "mps", "cuda", "cpu"],
        help="Where to run the model.",
    )

    args = parser.parse_args()
    return ArgParseArguments(
        model=args.model,
        images=args.images,
        number_of_guesses=args.number_of_guesses,
        device=args.device,
    )


# read the arguments before the slow imports below (torch, transformers take seconds to load),
# so --help and argument mistakes answer straight away
if __name__ == "__main__":
    arguments: ArgParseArguments = parse_arguments()

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # the odd op MPS lacks runs on CPU instead of failing
# everything needed is in the .pt file (or Hugging Face's local cache): never contact Hugging Face
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as functional  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.transforms import v2  # noqa: E402
from transformers import AutoConfig, AutoModel  # noqa: E402


# ---- the same classifier and image preparation as in dino-classifier-training.ipynb ----


class Classifier(nn.Module):
    def __init__(self, backbone, number_of_classes):
        super().__init__()
        self.backbone = backbone
        # the backbone's output starts with a class token (and, in DINOv3, register tokens) before the patch tokens
        self.number_of_tokens_before_patches = 1 + getattr(backbone.config, "num_register_tokens", 0)
        feature_size = 2 * backbone.config.hidden_size  # class token + mean of the patch tokens
        self.head = nn.Sequential(nn.LayerNorm(feature_size), nn.Dropout(0.2), nn.Linear(feature_size, number_of_classes))

    def image_fingerprint(self, images):
        backbone_output = self.backbone(pixel_values=images)
        patch_tokens = backbone_output.last_hidden_state[:, self.number_of_tokens_before_patches:]
        return torch.cat([backbone_output.pooler_output, patch_tokens.mean(dim=1)], dim=1)

    def forward(self, images):
        return self.head(self.image_fingerprint(images))


class PadToSquare:
    # white padding (most product photos are on white), so resizing never cuts off part of the board
    def __call__(self, image):
        width, height = image.size
        side = max(width, height)
        square_canvas = Image.new("RGB", (side, side), (255, 255, 255))
        square_canvas.paste(image, ((side - width) // 2, (side - height) // 2))
        return square_canvas


def make_evaluation_transform(image_size, normalisation_mean, normalisation_standard_deviation):
    # exactly what validation and test images got during training: no augmentation
    return v2.Compose([
        PadToSquare(),
        v2.ToImage(),
        v2.Resize((image_size, image_size), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(normalisation_mean, normalisation_standard_deviation),
    ])


# ---- inference ----


def choose_device(requested_device: str) -> torch.device:
    if requested_device != "auto":
        return torch.device(requested_device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class LoadedClassifier:
    classifier: Classifier
    evaluation_transform: v2.Compose
    class_names: list[str]
    run_name: str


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


def load_classifier(model_path: str, device: torch.device) -> LoadedClassifier:
    payload = torch.load(model_path, map_location="cpu", weights_only=False)
    artifact = SavedClassifierArtifact.from_payload(payload)
    configuration = artifact.configuration
    hugging_face_model_id = configuration.hugging_face_model_id

    # the saved file holds all weights (backbone and head); only the backbone's layout (its config) is needed.
    # Newer model files carry the config themselves; older ones use the copy cached on this machine during training.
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
    return LoadedClassifier(classifier, evaluation_transform, artifact.class_names, configuration.run_name)


def predict_image_classes(
    image_path: str, loaded: LoadedClassifier, device: torch.device, number_of_guesses: int
) -> list[tuple[str, float]]:
    with Image.open(image_path) as image:
        image_tensor = loaded.evaluation_transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = functional.softmax(loaded.classifier(image_tensor), dim=1)[0].cpu()
    top_probabilities, top_class_ids = probabilities.topk(min(number_of_guesses, len(loaded.class_names)))
    return [
        (loaded.class_names[class_id], float(probability))
        for probability, class_id in zip(top_probabilities, top_class_ids)
    ]


if __name__ == "__main__":
    logger.debug(f"Model: {arguments.model}")
    logger.debug(f"Images: {arguments.images}")

    device = choose_device(arguments.device)
    loaded_classifier = load_classifier(arguments.model, device)

    for image_path in arguments.images:
        if not os.path.isfile(image_path):
            logger.error(f"Not a file: {image_path}")
            continue
        try:
            guesses = predict_image_classes(image_path, loaded_classifier, device, arguments.number_of_guesses)
        except OSError as error:  # not an image Pillow can read
            logger.error(f"Couldn't read {image_path}: {error}")
            continue
        print(f"\n{image_path}")
        for rank, (class_name, probability) in enumerate(guesses, start=1):
            bar = "█" * round(probability * 20)
            print(f"  {rank}. {class_name:40s} {probability:6.1%}  {bar}")