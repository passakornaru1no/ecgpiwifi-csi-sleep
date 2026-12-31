FROM python:3.11-slim

# Install system dependencies for audio (ALSA), serial, and scientific libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libasound2-dev \
    alsa-utils \
    libatlas-base-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python requirements
RUN pip install --no-cache-dir \
    numpy \
    scipy \
    scikit-learn \
    pyyaml \
    pyserial \
    pygame \
    paho-mqtt

COPY rpi_core/ /app/rpi_core/
COPY assets/ /app/assets/

WORKDIR /app/rpi_core

# Run orchestrator
CMD ["python", "-u", "main.py", "--simulate"]
