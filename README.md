# DINO Classifier Training Base

This repository trains an image classifier on top of a DINO backbone. It contains an annotation tool, a training notebook, a quantization notebook, and two inference scripts.

## Workflow

```mermaid
flowchart TD
    DATASET[("dataset/<br>original images<br>annotated-classes.txt")]
    PREP[("prepared_dataset/<br>resized images<br>train.txt, val.txt, test.txt")]
    OUT[("model_output/<br>classifier_&lt;run&gt;.pt<br>model_comparison.json<br>*.onnx")]

    subgraph ANNOTATE["annotate-dataset.py"]
        A1["Label each image"]
    end

    subgraph TRAIN["dino-classifier-training.ipynb"]
        T1["Copy, resize, and split the annotated images"] --> T2["Train and compare the models"]
    end

    subgraph QUANTIZE["quantize-model.ipynb (optional)"]
        Q1["Export to ONNX and quantize to int8"]
    end

    subgraph INFER["inference.py / webcam-inference.py"]
        I1["Classify image files or webcam frames"]
    end

    DATASET <-- "reads images, writes labels" --> A1
    DATASET --> T1
    T1 --> PREP
    PREP --> T2
    T2 --> OUT
    PREP --> Q1
    OUT <-- "reads .pt, writes .onnx" --> Q1
    OUT -- ".pt or .onnx" --> I1
```

You do the steps in this order:

1. Install the dependencies.
2. Put the images in `dataset/`.
3. Annotate the images with `annotate-dataset.py`.
4. Train with `dino-classifier-training.ipynb`.
5. Optional: quantize the model with `quantize-model.ipynb`.
6. Classify images with `inference.py` or `webcam-inference.py`.

## 1. Install the dependencies

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The annotation tool uses Tkinter. If `import tkinter` fails, install the Tk package for your Python version.

If you use gated DINO models (for example DINOv3), run `hf auth login`. Then accept the model license on Hugging Face.

## 2. Put the images in the dataset folder

Copy the image files into `dataset/`. The annotation tool reads `.jpg`, `.jpeg`, `.png`, `.webp`, and `.bmp` files from the top level of the folder. It does not read subfolders.

## 3. Annotate the images

```bash
python annotate-dataset.py --output_folder dataset
```

The tool opens a window that shows one image at a time, in file name order. You type a class name for each image. The tool writes each change to `dataset/annotated-classes.txt` immediately, so you can quit at any time without data loss.

| Key | Action |
| --- | --- |
| Enter | Save the class name for the current image. |
| Tab | Complete the class name from the suggestions. |
| Up / Down | Move through the suggestions. |
| Left / Right | Go to the previous or next image. |
| Delete (empty text box) | Move the image to `dataset/deleted/`. |
| Ctrl+Z or Cmd+Z | Undo the last change. |
| Esc | Close the tool. |

## 4. Train the model

1. Open `dino-classifier-training.ipynb` in Jupyter.
2. Edit `MODEL_CONFIGURATIONS` in the first code cell to select the backbones to train.
3. Run all cells.

The notebook does these steps:

1. It checks Python, the libraries, the GPU, and the Hugging Face login.
2. It builds `prepared_dataset/` from `dataset/`. It resizes the annotated images and splits each class into train, validation, and test sets. `SPLIT_SHARES` sets the shares. The default is 70%, 15%, and 15%.
3. It trains each configuration. Each run writes `model_output/<run name>/classifier_<run name>.pt`.
4. It compares the runs and writes `model_output/model_comparison.json`.

The notebook reuses `prepared_dataset/` on the next run. If `annotated-classes.txt` or the preparation values in the first code cell change, the notebook builds the folder again. To force a new split, set `REBUILD_PREPARED_DATASET = True`.

Example: training curves for the run `dinov3-base-unfreeze2`. The dashed line marks the best epoch. The notebook keeps the model from that epoch.

![Training and validation curves](examples/training_curves.png)

## 5. Quantize the model (optional)

Quantization stores the model weights as 8-bit integers (int8) instead of 32-bit floats. The model file becomes smaller and inference on the CPU becomes faster. The accuracy can drop a small amount. The notebook measures the change for you.

1. Install the extra packages: `pip install onnx onnxruntime`.
2. Open `quantize-model.ipynb`.
3. Set `RUN_NAME` to the run to quantize. If you keep `None`, the notebook uses the best run from `model_comparison.json`.
4. Run all cells.

The notebook writes these files to `model_output/<run name>/`:

- `parts_classifier_<run name>.onnx`: the float32 ONNX model.
- `parts_classifier_<run name>_<configuration>.onnx`: one int8 model for each entry in `QUANTIZATION_CONFIGURATIONS`.

It also compares the accuracy, file size, and speed of each model.

Example: test-set confusion matrices for the run `dinov3-base-unfreeze2` (43 test images, 4 classes), before and after dynamic int8 quantization. The int8 model is the model in the inference examples in step 6.

| Before: ONNX float32, 43 of 43 correct | After: int8 dynamic, 42 of 43 correct |
| --- | --- |
| ![Confusion matrix of the float32 ONNX model](examples/confusion_matrix_dinov3-base-unfreeze2_onnx_float32.png) | ![Confusion matrix of the int8 dynamic ONNX model](examples/confusion_matrix_dinov3-base-unfreeze2_int8-dynamic.png) |

The change matrix shows the difference between the two models. Quantization moved one MEGA image from MEGA to NANO. All other predictions stayed the same.

![Change matrix, int8 dynamic minus float32](examples/confusion_matrix_dinov3-base-unfreeze2_int8-dynamic_change.png)

## 6. Classify images

Classify image files:

```bash
python inference.py --model model_output/<run name>/classifier_<run name>.pt image1.jpg image2.jpg
```

Classify a live webcam stream:

```bash
python webcam-inference.py --model model_output/<run name>/classifier_<run name>.pt
```

Both scripts accept a `.pt` file from step 4 or an `.onnx` file from step 5. Other options:

- `--number_of_guesses N`: show the N most likely classes. The default is 3.
- `--device auto|mps|cuda|cpu`: select where the model runs. The default is `auto`.
- `--camera-device N` (webcam only): select the camera. Use `--camera-device-list-all` to list the cameras.

### Examples

The int8 ONNX model runs on the CPU. It finds MEGA with 91.1% confidence. The full run takes less than 1 second, including the model load.

![Inference with the int8 ONNX model](examples/image.png)

The next example classifies one photo with two models. The int8 ONNX model runs on the CPU and the `.pt` model runs on the Mac GPU. Both models give UNO as the top class. The `.pt` run takes 15 seconds, and the model load uses most of that time.


![Inference with the int8 ONNX model and the .pt model](examples/image2.png)

## Folder layout

| Path | Content | Created by |
| --- | --- | --- |
| `dataset/` | Images | You (step 2) |
| `dataset/annotated-classes.txt` | The class of each image | `annotate-dataset.py` |
| `prepared_dataset/` | Resized images and the train, validation, and test split | Training notebook |
| `model_output/` | Trained models, reports, and ONNX models | Training and quantization notebooks |

## Pre-commit hooks

```bash
pip install pre-commit
pre-commit install
```

The hooks do two things before each commit:

- They remove outputs and execution counts from `*.ipynb` files.
- They format Python files with Black.
