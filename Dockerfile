# Use Ubuntu 22.04 (linux/amd64 so Apple Silicon emulates Blender 3.6 x64 cleanly)
FROM --platform=linux/amd64 ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# Core system tools and headless OpenGL/X11 libraries for Blender & GLFW
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-dev \
    libgl1-mesa-dev \
    libgl1-mesa-dri \
    libglu1-mesa \
    libxi6 \
    libxrender1 \
    libxkbcommon0 \
    libsm6 \
    libxext6 \
    libdbus-1-3 \
    libglib2.0-0 \
    xvfb \
    wget \
    xz-utils \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Blender 3.6 LTS (no official Linux ARM64 binary exists for 3.6)
RUN wget -q https://download.blender.org/release/Blender3.6/blender-3.6.5-linux-x64.tar.xz \
    && tar -xf blender-3.6.5-linux-x64.tar.xz -C /opt/ \
    && ln -s /opt/blender-3.6.5-linux-x64/blender /usr/local/bin/blender \
    && rm blender-3.6.5-linux-x64.tar.xz

# Install Python dependencies exclusively via pip (avoids apt python3-opencv conflict)
COPY requirements.txt requirements-dev.txt /tmp/
RUN pip3 install --no-cache-dir --upgrade pip \
    && pip3 install --no-cache-dir -r /tmp/requirements-dev.txt

ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

WORKDIR /app
COPY . /app

# Ensure editable package import works from any cwd
RUN pip3 install --no-cache-dir --no-deps -e .

CMD ["/bin/bash"]
