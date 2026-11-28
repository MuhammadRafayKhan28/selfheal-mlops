# One image for the API, the closed-loop worker, the Streamlit UI and the MLflow server.
#   docker build -f deploy/Dockerfile -t selfheal-serve .
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
COPY benchmarks ./benchmarks
COPY ui ./ui
RUN pip install --no-cache-dir --no-deps -e . && mkdir -p /app/state /app/models /app/data
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true
EXPOSE 8000 8100 8501 5000
CMD ["uvicorn", "selfheal.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
