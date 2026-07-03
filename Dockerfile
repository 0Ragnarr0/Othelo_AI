# AlphaZero Othello training image (GPU). Base already ships Python + CUDA + PyTorch.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /workspace

ENV PYTHONUNBUFFERED=1 \
    MODEL_PATH=/outputs/nn_latest.pt \
    BEST_MODEL_PATH=/outputs/nn_best.pt \
    REPORT_PATH=/outputs/training_report.md \
    STATE_PATH=/outputs/training_state.json

# Project requirements (torch is already in the base image; this is a no-op
# unless requirements.txt grows new deps later). Copied first for layer caching.
COPY python_ai/requirements.txt /workspace/python_ai/requirements.txt
RUN pip install --no-cache-dir -r /workspace/python_ai/requirements.txt

COPY . /workspace

RUN mkdir -p /outputs && chmod +x /workspace/docker-entrypoint.sh

# Checkpoints/reports are written here; mount a volume to persist them.
VOLUME ["/outputs"]

# Full-scale defaults tuned for a single strong GPU (RTX 4090, 24 GB). The
# network stays at the env defaults (256 filters x 20 blocks). Override any arg
# at `docker run` time, and on CPU drop --parallel-games to ~1 or it will crawl.
ENTRYPOINT ["/workspace/docker-entrypoint.sh"]
CMD ["--use-gumbel", \
     "--mcts-simulations", "100", \
     "--gumbel-max-considered", "16", \
     "--iterations", "50", \
     "--lr-total-iterations", "50", \
     "--no-arena", \
     "--self-play-games", "512", \
     "--parallel-games", "512", \
     "--value-target-blend", "0.5", \
     "--epochs", "2", \
     "--batch-size", "512", \
     "--device", "auto", \
     "--model", "/outputs/nn_latest.pt", \
     "--best-model", "/outputs/nn_best.pt", \
     "--report", "/outputs/training_report.md", \
     "--state", "/outputs/training_state.json"]
