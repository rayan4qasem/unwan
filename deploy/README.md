# Hosting the demo

## Streamlit Community Cloud (free, recommended)

1. Sign in at **share.streamlit.io** with the GitHub account that owns this repository.
2. **Create app** → **Deploy a public app from GitHub**.
3. Repository `rayan4qasem/unwan`, branch `main`, main file path **`demo/app.py`**.
4. App URL: choose a name (the live demo uses `unwan-riyadh`, at https://unwan-riyadh.streamlit.app).
5. **Advanced settings** → Python version **3.13**. Deploy.

The first build takes a few minutes. It installs `demo/requirements.txt` (next to the
entrypoint), whose versions match `uv.lock`, and the app imports `unwan` from `src/`. Every push to
`main` redeploys it. The app uses about 0.5 GB of memory. Free apps sleep after some days without
visitors; a visitor can wake one with a click.

## Any Docker host

`space/` holds a Dockerfile that downloads the repository from GitHub at build time and serves the
demo on port 7860. It works on Hugging Face Spaces (Docker Spaces now need a paid plan) or any
host that runs a Dockerfile:

    docker build -t unwan-demo deploy/space && docker run -p 7860:7860 unwan-demo

The API image is the `Dockerfile` at the repository root.
