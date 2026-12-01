# The container for running this project on CHTC (HTCondor). Built on the laptop with Docker for linux/amd64 and
# pushed to a registry; CHTC jobs use it with "container_image = docker://<account>/wtm:<tag>".
# Base: the same PyTorch and CUDA as faistos (torch 2.14.1 + CUDA 12.6).
FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime

# System libraries: OpenGL without a screen (EGL on GPU nodes, OSMesa on CPU-only nodes) for MuJoCo rendering,
# and swig + a C compiler for gymnasium's Box2D (the CarRacing task).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglvnd0 libegl1 libgles2 libosmesa6 libglew2.2 \
        swig build-essential git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Tell EGL where the NVIDIA driver is when the job runs with the host's GPU libraries (apptainer --nv).
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && \
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# The project's Python packages (requirements.txt of the repository), plus PyOpenGL for OSMesa rendering.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt PyOpenGL

# Rendering without a screen by default; GPU jobs set MUJOCO_GL=egl in their wrapper script.
ENV MUJOCO_GL=osmesa
WORKDIR /work
