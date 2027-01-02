# CPU by default. For an NVIDIA GPU with driver 525 or newer:
#   docker build -t kvern-gpu --build-arg TORCH_VERSION=2.14.1 \
#     --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 .
#   docker run --gpus all -p 127.0.0.1:8000:8000 kvern-gpu --config configs/rtx2050.yaml
# The index must have that version. Each CUDA index stops at some version of PyTorch.
FROM python:3.13-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=2.16.0

# The wheel comes from the index that has the wanted build, and what it needs from PyPI, because
# downloads of the other packages from the PyTorch index can hang.
RUN pip install --no-cache-dir --no-deps "torch==${TORCH_VERSION}" --index-url ${TORCH_INDEX} \
    && pip install --no-cache-dir "torch==${TORCH_VERSION}"

WORKDIR /app
# Install the dependencies with an empty package first. They then stay cached when only the
# source changes.
COPY pyproject.toml ./
RUN mkdir -p src/kvern && touch README.md src/kvern/__init__.py \
    && pip install --no-cache-dir . && pip uninstall --yes kvern
COPY README.md LICENSE ./
COPY src ./src
# Without removing `build`, the empty package would be installed again. The import checks that.
RUN rm -rf build && pip install --no-cache-dir --no-deps . \
    && cd / && python -c "from kvern import InferenceEngine"
COPY configs ./configs

RUN useradd --create-home kvern && mkdir /models && chown kvern /models
USER kvern
ENV HF_HOME=/models PYTHONUNBUFFERED=1
VOLUME /models
EXPOSE 8000

# The first start downloads the model, which can take several minutes.
HEALTHCHECK --interval=10s --timeout=5s --start-period=15m --start-interval=2s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/ready', timeout=4)"]

ENTRYPOINT ["kvern-server", "--host", "0.0.0.0", "--log-format", "json"]
CMD ["--config", "configs/cpu.yaml"]
