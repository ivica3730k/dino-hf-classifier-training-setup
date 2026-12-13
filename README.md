# DINO Classifier Training Base

Base repository for preparing image datasets, annotating classes, training DINO-based classifiers, and running inference.

## Dataset layout

- Put raw/unlabeled images in: `dataset/`
- Keep dataset metadata in the same folder (for example `classes.txt`)
- Class annotations are written to: `dataset/annotated-classes.txt` by `annotate-dataset.py`

## Main workflow

1. Prepare/clean dataset metadata:
   - `python cleanup_dataset.py --output_folder dataset`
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

## Notes

- `scrape.py` is intentionally ignored from publishing scope for now.
- Training outputs are not committed (`prepared_dataset/`, `model_output/`, local caches).
