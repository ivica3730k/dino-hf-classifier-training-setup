# DINO Classifier Training Base

This repository trains an image classifier on top of a DINO backbone. It contains an annotation tool, a training notebook, a quantization notebook, and two inference scripts.

## Workflow

```mermaid
flowchart TD
    IMG[("dataset/<br>original images")]

    subgraph ANNOTATE["annotate-dataset.py"]
        A1["Show each image"] --> A2["You type its class"]
    end

    LABELS[("dataset/annotated-classes.txt")]

    subgraph TRAIN["dino-classifier-training.ipynb"]
        T1["Check the environment"] --> T2["Prepare: copy and resize the annotated images,<br>split each class into train/val/test"]
        T2 --> T3["Train each configuration"] --> T4["Compare the runs"]
    end

    PREP[("prepared_dataset/<br>resized images, train.txt, val.txt, test.txt")]
    PT[("model_output/&lt;run&gt;/classifier_&lt;run&gt;.pt")]
    CMP[("model_output/model_comparison.json")]

    subgraph QUANTIZE["quantize-model.ipynb (optional)"]
        Q1["Export to ONNX float32"] --> Q2["Quantize to int8<br>(calibrate on train images)"]
        Q2 --> Q3["Compare accuracy, size, and speed<br>on test images"]
    end

    ONNX[("model_output/&lt;run&gt;/*.onnx")]

    subgraph INFER["inference.py / webcam-inference.py"]
        I1["Classify image files or webcam frames"]
    end

    IMG --> A1
    A2 --> LABELS
    IMG --> T2
    LABELS --> T2
    T2 --> PREP
    PREP --> T3
    T3 --> PT
    T4 --> CMP
    PT --> Q1
    CMP -. "picks the best run" .-> Q1
    PREP --> Q2
    PREP --> Q3
    Q2 --> ONNX
    PT --> I1
    ONNX --> I1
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
