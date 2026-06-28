FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /workspace

ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=/outputs/nn_latest.pt
ENV BEST_MODEL_PATH=/outputs/nn_best.pt
ENV REPORT_PATH=/outputs/training_report.md
ENV STATE_PATH=/outputs/training_state.json

COPY . /workspace

RUN mkdir -p /outputs
RUN chmod +x /workspace/docker-entrypoint.sh

ENTRYPOINT ["/workspace/docker-entrypoint.sh"]
CMD ["--iterations", "1", "--self-play-games", "150", "--mcts-simulations", "150", "--arena-games", "5", "--epochs", "1", "--batch-size", "64", "--device", "auto", "--model", "/outputs/nn_latest.pt", "--best-model", "/outputs/nn_best.pt", "--report", "/outputs/training_report.md", "--state", "/outputs/training_state.json"]
