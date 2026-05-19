FROM pytorch/pytorch:2.6.0-cuda12.6-cudnn9-runtime

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    RAF_DATASET_DIR=/data/raf_dataset \
    RAF_OUTPUT_DIR=/app/outputs \
    RAF_NUM_WORKERS=0

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --break-system-packages -r requirements.txt

COPY main.py .

CMD ["python", "main.py"]
