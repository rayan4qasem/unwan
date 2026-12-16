# Hugging Face Space (Docker SDK) for the Unwan demo. The Space holds only this file and
# README.md: the code, gazetteer and models are cloned from GitHub at build time, so
# "Factory rebuild" in the Space settings picks up the latest commit on main.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir uv
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ARG REPO=https://github.com/rayan4qasem/unwan.git
ARG REF=main
RUN git clone --depth 1 --branch "$REF" "$REPO" /home/user/app
WORKDIR /home/user/app
# CRF parser only: no PyTorch, so the image stays small and starts fast on the free CPU tier
RUN uv sync --frozen --no-dev --extra demo
EXPOSE 7860
CMD [".venv/bin/streamlit", "run", "demo/app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
