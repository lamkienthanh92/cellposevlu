FROM python:3.10-slim

# OpenCV needs these system libs; build-essential covers compiling
# numba/llvmlite (Omnipose dependencies) if no prebuilt wheel matches
# this platform.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download the Omnipose model weights at BUILD time and bake them
# into the image, instead of letting the container fetch them lazily
# on first request. Two reasons this matters here specifically:
#   1. Cold-start latency: every time this Space goes idle and wakes
#      up, a lazy download adds ~20-30s before the first request.
#   2. Reproducibility: cellpose_omni downloads weights from
#      https://raw.githubusercontent.com/kevinjohncutler/omnipose-models/main/...
#      -- an unpinned "main" branch, not a versioned release. If that
#      file is ever updated upstream, a freshly-downloaded copy (e.g.
#      in a throwaway Colab session) can silently differ from what
#      this image has cached, causing different segmentation results
#      from IDENTICAL code (this happened during development -- see
#      classifier_config.json calibration_history). Baking the weights
#      in at build time freezes exactly which weights this deployment
#      uses, so behaviour only changes when this image is deliberately
#      rebuilt.
RUN python -c "from pipeline.segmentation import get_model; get_model()"

# Hugging Face Spaces expects the app to listen on port 7860
EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
