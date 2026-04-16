# Desert101 Image Classifier (PyTorch)

This project trains a small CNN (TinyVGG-style) to classify desert images and provides a simple inference script to run a single-image prediction.

## Project structure

```text
C:\PythonProject
├─ data/
│  └─ desert101/
│     ├─ train/
│     ├─ test/
│     └─ sample_img.jpg
├─ models/
│  └─ DesertClassifier.pth
├─ plots/
│  └─ loss_accuracy_curves.png
├─ main.py
├─ predictions.py
├─ model_builder.py
├─ engine.py
├─ data_setup.py
├─ utils.py
└─ requirements.txt
```

## Requirements

- Python 3.10+ recommended (this repo also runs on newer versions if your PyTorch build supports it)
- PyTorch + torchvision

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Data

Training expects the dataset to be under:

```text
data/desert101/train/<class_name>/*.jpg
data/desert101/test/<class_name>/*.jpg
```

## Train the model

Run training:

```bash
python main.py
```

What this does:

- Builds `Desert101Model` (see `model_builder.py`)
- Trains/evaluates (see `engine.py`)
- Saves weights to `models/DesertClassifier.pth`
- Plots loss/accuracy curves (see `utils.plot_loss_curves`)
- Saves the plot to `plots/loss_accuracy_curves.png`

## Run a single-image prediction

The inference script loads `models/DesertClassifier.pth` and predicts on:

- `data/desert101/sample_img.jpg`

Run:

```bash
python predictions.py
```

Output example:

```text
Predicted class: 0
```

Note: the current inference script prints the **class index** (0..N-1). If you want to map this to the original class name, you can store/load `class_names` from training and use it during inference.

## Training curves (saved plot)

![Loss and accuracy curves](./plots/loss_accuracy_curves.png)

## Common issues

### 1) `size mismatch` when loading the model

This happens when the model architecture in `predictions.py` doesn’t match the architecture used during training.

Make sure the `hidden_unit` value used to construct `Desert101Model` in `predictions.py` matches the one used in `main.py`.

### 2) `No such file or directory` for the image

Make sure the image file exists at the path referenced by `predictions.py` (default: `data/desert101/sample_img.jpg`).

## Notes

- Model file: `models/DesertClassifier.pth`
- Plot file: `plots/loss_accuracy_curves.png`
