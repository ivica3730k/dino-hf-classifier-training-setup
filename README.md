# DINO Classifier Training Base

Base repository for preparing image datasets, annotating classes, training DINO-based classifiers, and running inference.

## How to use

1. **Install dependencies**

   ```bash
   python3.14 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Prepare your dataset files in `dataset/`**
   - put raw/unlabeled images in `dataset/`
   - ensure `classes.txt` is already present in `dataset/` (it is generated automatically by internal data preparation tooling before this workflow)

3. **Annotate images (annotation tool)**

   ```bash
   python annotate-dataset.py --output_folder dataset
   ```

   This opens the annotation UI and writes labels to `dataset/annotated-classes.txt`.

4. **Train model**
   - open and run: `dino-classifier-training.ipynb`
   - the notebook also performs the train/validation/test split during training setup

5. **(Optional) Quantize for faster inference / lower model complexity**
   - open and run: `quantize-model.ipynb`
   - export a quantized ONNX model (for example int8) for a smaller/faster model at inference time

6. **Run inference**

   ```bash
   python inference.py --model <path-to-model.pt> <image1> <image2>
   ```

   You can use either:
   - a trained `.pt` model from training, or
   - a quantized `.onnx` model produced from the quantization notebook

## Dataset layout/reference

- Put raw/unlabeled images in: `dataset/`
- `classes.txt` is generated automatically by internal data preparation tooling
- Class annotations are written to: `dataset/annotated-classes.txt` by `annotate-dataset.py`

## Pre-commit hooks

```bash
pip install pre-commit
pre-commit install
```

This repository runs two pre-commit checks:
- clears notebook outputs/execution counts for `*.ipynb`
- formats Python files with Black

