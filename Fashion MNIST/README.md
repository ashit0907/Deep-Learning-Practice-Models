# Fashion-MNIST Classification in PyTorch (MLP vs. VGG16 Transfer Learning)

Practice multi-class image classification notebooks (`10` Fashion-MNIST classes) in PyTorch comparing a custom feed-forward neural network on a smaller subset against transfer learning with a pretrained `VGG16` backbone[cite: 6, 8].

## Notebooks & Metrics
- **Small Subset MLP (`fashion_mnist_small_mlp_pytorch.ipynb`):**[cite: 8]
  - **Dataset:** `fmnist_small.csv` (`6,000` rows × `785` columns: `1` label + `784` pixel features; excluded from repository)[cite: 8]
  - **Split & Scaling:** `80/20` train-test split (`torch.manual_seed(42)`, `random_state=42`), pixel values normalized by `/ 255.0`, `batch_size=32`[cite: 8]
  - **Architecture (`myNN`):** `Linear(784, 128)` → `ReLU` → `Linear(128, 64)` → `ReLU` → `Linear(64, 10)`[cite: 8]
  - **Logged Results (`100` epochs, `CrossEntropyLoss`, `SGD`, `lr=0.1`):** `Epoch 1` loss `1.3216368440786999` → `Epoch 50` loss `0.10084663986538847` → `Epoch 100` loss `0.008310633393703028`; **Test Accuracy: `78.83333333333333%`**[cite: 8]

- **Full Dataset VGG16 Transfer Learning (`fashion_mnist_vgg16_transfer_learning.ipynb`):**[cite: 6]
  - **Dataset:** `fashion-mnist_train.csv` (`60,000` rows × `785` columns: `1` label + `784` `28x28` pixels; excluded from repository)[cite: 6]
  - **Split & Transforms:** `80/20` train-test split (`torch.manual_seed(42)`, `random_state=42`), `28x28` grayscale stacked to `3` channels, resized to `256`, center-cropped to `254`, normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`, `batch_size=32` (`pin_memory=True`)[cite: 6]
  - **Architecture:** Pretrained `VGG16` with `vgg16.features` frozen (`requires_grad = False`) and custom classifier `25088 -> 1024 -> 512 -> 10` (`ReLU`, `Dropout(0.5)`)[cite: 6]
  - **Logged Results (`Adam`, `lr=0.0001`, `CrossEntropyLoss`, `10` epochs):** `Epoch 1` avg loss `0.36879556955893833` → `Epoch 2` avg loss `0.2146255618110299`[cite: 6]

## How to Run
1. Install dependencies: `pip install -r requirements.txt`[cite: 6, 8]
2. Place `fmnist_small.csv` and/or `fashion-mnist_train.csv` in the expected working/Colab directory and run all cells in the target notebook (both train dynamically with no pre-saved model files)[cite: 6, 8].