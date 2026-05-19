# RAF CNN Training

This project trains a PyTorch CNN for RAF-style facial expression classification.

## Dataset Layout

Put the dataset in ImageFolder format:

```text
raf_dataset/
  train/
    class_1/
      image.jpg
    class_2/
      image.jpg
  test/
    class_1/
      image.jpg
    class_2/
      image.jpg
```

The class folder names can be your actual emotion labels. `torchvision.datasets.ImageFolder` will map them automatically.

## Run Locally

Install dependencies in your virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run training:

```powershell
.\.venv\Scripts\python.exe main.py
```

Optional settings:

```powershell
$env:RAF_DATASET_DIR="C:\path\to\raf_dataset"
$env:RAF_OUTPUT_DIR="outputs"
$env:RAF_EPOCHS="10"
$env:RAF_NUM_WORKERS="0"
.\.venv\Scripts\python.exe main.py
```

## Run With Docker

Build the image:

```powershell
docker build -t raf-cnn .
```

Run on CPU:

```powershell
docker run --rm `
  -v "${PWD}\raf_dataset:/data/raf_dataset:ro" `
  -v "${PWD}\outputs:/app/outputs" `
  raf-cnn
```

Run on an NVIDIA GPU:

```powershell
docker run --rm --gpus all --shm-size=2g `
  -v "${PWD}\raf_dataset:/data/raf_dataset:ro" `
  -v "${PWD}\outputs:/app/outputs" `
  raf-cnn
```

For GPU Docker runs, Docker Desktop needs NVIDIA GPU support, and the host must have a working NVIDIA driver. You do not need to install CUDA inside this project because the Docker image already includes CUDA-enabled PyTorch.

This project uses a CUDA 12.6 PyTorch image because older NVIDIA GPUs such as the GeForce MX330 use compute capability 6.1. Newer CUDA 12.8 PyTorch images may detect the GPU but fail because they no longer ship kernels for that architecture.

The `--shm-size=2g` option gives PyTorch enough shared memory for data loading. The Docker image also defaults `RAF_NUM_WORKERS=0`, which is slower but more reliable on Docker Desktop. If you want faster loading, try:

```powershell
docker run --rm --gpus all --shm-size=4g `
  -e RAF_NUM_WORKERS=2 `
  -v "${PWD}\raf_dataset:/data/raf_dataset:ro" `
  -v "${PWD}\outputs:/app/outputs" `
  raf-cnn
```

## Outputs

Training writes these files to `outputs/`:

```text
best_raf_cnn_100.pth
final_raf_cnn_100.pth
confusion_matrix_raf_cnn_100.png
loss_curve_raf_cnn_100.png
accuracy_curve_raf_cnn_100.png
```

## Quick GPU Check

Inside Docker:

```powershell
docker run --rm --gpus all raf-cnn python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```
