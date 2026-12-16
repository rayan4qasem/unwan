# The Unwan demo as a Docker image (Hugging Face Docker Space or any Docker host). The code,
# gazetteer and models are downloaded from GitHub at build time; rebuild to pick up new commits.
# Free hosting without Docker: Streamlit Community Cloud, see deploy/README.md.
FROM python:3.13-slim
RUN pip install --no-cache-dir uv && useradd -m -u 1000 user
USER user
ENV HOME=/home/user PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ARG REPO=rayan4qasem/unwan
ARG REF=main
# the source tarball of $REF (no git needed in the image)
RUN python -c "import io, pathlib, tarfile, urllib.request; \
url = 'https://codeload.github.com/$REPO/tar.gz/$REF'; \
tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read())).extractall('/home/user', filter='data'); \
next(pathlib.Path('/home/user').glob('unwan-*')).rename('/home/user/app')"
WORKDIR /home/user/app
# CRF parser only: no PyTorch, so the image stays small and starts fast on the free CPU tier
RUN uv sync --frozen --no-dev --extra demo
EXPOSE 7860
CMD [".venv/bin/streamlit", "run", "demo/app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
