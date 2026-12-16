# API image. The processed gazetteer, road graph and trained models are copied in, so the image
# runs offline. Build after `make gazetteer roads train eval`.
# docker build -t unwan . && docker run -p 8000:8000 unwan
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
# No torch: the API serves the CRF parser (the BiLSTM needs `--extra neural`).
RUN uv sync --no-dev --frozen
COPY data/processed ./data/processed
COPY models ./models
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "unwan.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
