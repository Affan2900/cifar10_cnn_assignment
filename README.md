# CIFAR-10 Image Classification with a CNN (PyTorch)

A convolutional neural network trained from scratch in PyTorch to classify the CIFAR-10 dataset (60,000 color images of 32×32 pixels across 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

**Test accuracy: 83.23%** (test loss 0.4824)

## Approach

**Data and preprocessing**
- 50,000 training images split into 45,000 train / 5,000 validation (fixed seed); the 10,000 test images are used only once, at the end.
- Per-channel mean/std are computed from the 45,000 training images only and used to standardize all splits, so no information leaks from validation or test.
- Training augmentation: random crop (32×32 with 4-pixel padding) and random horizontal flip. Validation and test images are only standardized.

**Model** (about 0.62M parameters)

| Stage | Layers | Output shape |
|---|---|---|
| Block 1 | Conv(3→32) → BatchNorm → ReLU → MaxPool | 32×16×16 |
| Block 2 | Conv(32→64) → BatchNorm → ReLU → MaxPool | 64×8×8 |
| Block 3 | Conv(64→128) → BatchNorm → ReLU → MaxPool | 128×4×4 |
| Classifier | Flatten → Dropout(0.3) → Linear(2048→256) → ReLU → Dropout(0.3) → Linear(256→10) | 10 logits |

**Training**
- The Training process was carried out on a Google Collab GPU
- Loss: cross-entropy. Optimizer: Adam (lr = 1e-3, weight decay = 1e-4).
- Learning rate schedule: cosine annealing over 30 epochs. Batch size: 64.
- Backpropagation per batch: `forward pass` → `loss` → `loss.backward()` → `optimizer.step()`.
- The weights from the epoch with the best validation accuracy are kept.

## Results

| Metric | Value |
|---|---|
| Best validation accuracy | about 83.5% |
| Test accuracy | 83.23% |
| Test loss | 0.4824 |
| Macro-average F1 | 0.831 |

