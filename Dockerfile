FROM python:3.10-slim

# PHASE 0: Install minimal Linux system libraries for OpenCV
# We use the modern Bookworm package names to avoid the 'obsolete' error
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libgl1 \
    libxcb1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user:user ./requirements.txt /home/user/app/requirements.txt

# PHASE 1: Force CPU-only PyTorch (No NVIDIA drivers allowed)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# PHASE 2: Install the rest of your app
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# PHASE 3: Kill the bloated OpenCV and replace it with Headless
RUN pip uninstall -y opencv-python && \
    pip install opencv-python-headless

COPY --chown=user:user . /home/user/app/

ENV MPLCONFIGDIR=/tmp/matplotlib
ENV YOLOV8_CACHE_DIR=/tmp/yolov8
ENV NUMBA_CACHE_DIR=/tmp/numba

USER user
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]