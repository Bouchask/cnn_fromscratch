# CNN from Scratch — MNIST Digit Classification

A learning project implementing a convolutional neural network directly with **NumPy**, including convolution, max pooling, dense layers, softmax and manual backpropagation. It uses scikit-learn for evaluation, not for the network itself.

## Architecture

```mermaid
flowchart LR
    A["28 × 28 grayscale input"] --> B["Conv2D: 8 filters, 3 × 3"]
    B --> C["ReLU"]
    C --> D["MaxPool: 2 × 2"]
    D --> E["Flatten: 1,352"]
    E --> F["Dense: 10 logits"]
    F --> G["Softmax"]
```

## Reproduce

Python 3.10+ recommended. Use a clean virtual environment.

```bash
git clone https://github.com/Bouchask/cnn_fromscratch.git
cd cnn_fromscratch
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Obtain the MNIST PNG dataset from a legitimate source and arrange it as `mnist_png/training/0/...` and `mnist_png/testing/0/...` (one folder per digit, 0–9). The preparation script recombines the original splits and creates a stratified 70/15/15 custom split with a fixed random seed; use a fresh `data/` directory each time to avoid leftover images.

```bash
python prepare_data.py
python train.py
python test.py
```

Training saves `cnn_model.ok` and `result/training_plot.png`. Evaluation prints accuracy, a classification report and a confusion matrix. Only load pickle checkpoints you generated or otherwise trust.

## Engineering validation

```bash
python -m unittest discover -s tests -v
```

The tests check batch ordering and feature/label alignment, probability normalization and a finite forward/backward pass on synthetic data without downloading MNIST. For the full dataset, rerun training and evaluation: previous validation scores are not a reliable benchmark because the original validation loop shuffled examples before comparing predictions against ordered labels.

## Repository map

- `cnn_layers.py`: vectorized layers and gradients
- `model.py`: CNN composition
- `prepare_data.py`, `data_loader.py`: custom stratified dataset preparation and loading
- `train.py`, `test.py`: training and held-out evaluation
- `tests/`: deterministic regression tests

This is an educational implementation, not a claim of state-of-the-art MNIST performance.
