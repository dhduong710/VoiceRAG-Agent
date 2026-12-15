# VoiceRAG-Agent public demo for a Hugging Face Docker Space (free CPU basic).
# deploy_space.py uploads this file as the Space's root Dockerfile.
# Local check:  docker build -f deploy/space/Dockerfile -t voicerag-space .
#               docker run -p 7860:7860 voicerag-space

ARG PYTHON_IMAGE=python:3.11-slim

# --- llama-server (TV4 runtime). The llama-cpp-python source release vendors a
# pinned llama.cpp, so the build needs only PyPI, not a git checkout.
FROM ${PYTHON_IMAGE} AS llama
ARG LLAMA_CPP_PYTHON=0.3.38
# Portable x86 flags for Spaces. On a VM that builds its own image (deploy/vm),
# use -DGGML_NATIVE=ON so ARM (Oracle Ampere) and x86 both get their best kernels.
ARG GGML_CPU_FLAGS="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON"
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
RUN pip download --no-deps --no-binary :all: "llama-cpp-python==${LLAMA_CPP_PYTHON}" \
    && tar xzf llama_cpp_python-*.tar.gz \
    && cmake -S llama_cpp_python-*/vendor/llama.cpp -B out -DCMAKE_BUILD_TYPE=Release \
       -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
       ${GGML_CPU_FLAGS} \
    && cmake --build out --target llama-server -j"$(nproc)" \
    && install -m 755 out/bin/llama-server /usr/local/bin/llama-server

# --- App
FROM ${PYTHON_IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=llama /usr/local/bin/llama-server /usr/local/bin/llama-server

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 PYTHONUTF8=1 \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

COPY --chown=user pyproject.toml ./
COPY --chown=user src ./src
RUN pip install --no-cache-dir --user -e ".[asr,tts]" "huggingface_hub>=0.24,<2"

# Models are baked into the image so a restart does not download them again.
COPY --chown=user configs ./configs
COPY --chown=user scripts ./scripts
ARG SKIP_MODELS=0
RUN if [ "$SKIP_MODELS" = 1 ]; then echo "Skipping model download"; else python scripts/setup_models.py; fi

COPY --chown=user deploy/space/start.sh ./start.sh
RUN mkdir -p runtime
EXPOSE 7860
CMD ["bash", "start.sh"]
