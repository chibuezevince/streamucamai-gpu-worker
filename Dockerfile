FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV STREAMUCAMAI_DEVICE=cuda
ENV STREAMUCAMAI_VERIFY_DEVICE=1

RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-venv \
    python3-pip \
    build-essential \
    python3.11-dev \
    wget \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /app/models

RUN python -c "\
import insightface; \
app = insightface.app.FaceAnalysis(name='buffalo_l', root='/app/models', allowed_modules=['detection','recognition','landmark_2d_106']); \
app.prepare(ctx_id=-1); \
print('Buffalo L model downloaded')"

RUN wget -q -O /app/models/inswapper_128.onnx \
    https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx \
    && echo "inswapper_128 model downloaded" \
    || echo "Warning: could not download inswapper_128 model at build time"

RUN python -c "\
import onnxruntime as ort; \
ort.preload_dlls(); \
assert 'CUDAExecutionProvider' in ort.get_available_providers(), ort.get_available_providers(); \
s = ort.InferenceSession('/app/models/inswapper_128.onnx', providers=['CPUExecutionProvider']); \
print('onnxruntime', ort.__version__, 'providers', ort.get_available_providers(), 'swapper', s.get_inputs()[0].shape)"

COPY face_swap.py .
COPY stream_handler.py .
COPY worker.py .

EXPOSE 8765

CMD ["python", "worker.py"]
