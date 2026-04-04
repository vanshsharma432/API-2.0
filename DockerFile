# Use the slim version to save massive amounts of space and deployment time
FROM python:3.10-slim

# 1. Create the user FIRST
RUN useradd -m -u 1000 user

# 2. Install required system dependencies for OpenCV and AI models
RUN apt-get update && apt-get install -y \
    libgl1 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 3. Switch to the user's home directory
WORKDIR /home/user/app

# 4. Copy requirements and install
COPY --chown=user:user ./requirements.txt /home/user/app/requirements.txt
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# 5. Copy the rest of the application code WITH correct permissions
COPY --chown=user:user . /home/user/app/

# 6. Set environment variables to prevent permission errors with cache
# AI libraries love to write to cache. This forces them to write to safe, writable temp folders.
ENV MPLCONFIGDIR=/tmp/matplotlib
ENV YOLOV8_CACHE_DIR=/tmp/yolov8
ENV NUMBA_CACHE_DIR=/tmp/numba

# 7. Switch to the non-root user
USER user

# Command to run the FastAPI app on the port Hugging Face expects
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]