# Deployment

RAG QA Command Center is a self-contained Streamlit app. It loads bundled CSV files from `./data` and `./docs` and does not require external services for the default run.

## Local run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Docker run

```bash
docker build -t rag-qa-command-center:1.0.0 .
docker run --rm -p 8501:8501 rag-qa-command-center:1.0.0
```

Open:

```text
http://localhost:8501
```

## Docker Compose

```bash
docker compose up --build
```

## Docker smoke check

```bash
python scripts/docker_smoke.py --image rag-qa-command-center:ci
```

This builds the image, starts the container, verifies that it remains running, and checks Streamlit's health endpoint.

## Release notes

The app is packaged for deterministic portfolio review and reproducible local evaluation. CI verifies Python checks, Docker image construction, and container startup through Streamlit's health endpoint. It is not a live RAG monitoring or serving platform.
