# DINO Classifier Training Base

Base repository for preparing image datasets, annotating classes, training DINO-based classifiers, and running inference.

## Dataset layout

- Put raw/unlabeled images in: `dataset/`
- `classes.txt` is generated automatically by the scrape workflow/tooling (do not create/edit it manually)
- Class annotations are written to: `dataset/annotated-classes.txt` by `annotate-dataset.py`

## Main workflow

1. Run the scrape workflow/tooling to populate `dataset/` and auto-generate `classes.txt`
2. Annotate images:
   - `python annotate-dataset.py --output_folder dataset`
3. Train models in notebook:
   - `dino-classifier-training.ipynb`
4. Run inference:
   - `python inference.py --model <path-to-model.pt> <image1> <image2>`

## Install

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Pre-commit hooks

```bash
pip install pre-commit
pre-commit install
```

This repository runs two pre-commit checks:
- clears notebook outputs/execution counts for `*.ipynb`
- formats Python files with Black

