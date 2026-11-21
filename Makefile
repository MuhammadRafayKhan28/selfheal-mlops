.PHONY: install reproduce synthetic test docker-train mlflow-ui benchmark up down

export PYTHONPATH := $(CURDIR)/src

install:
	pip install -r requirements.txt

reproduce:            ## Deliverable 1 on real Sparkov data
	bash ./reproduce.sh

synthetic:            ## quick smoke test on generated data
	bash ./reproduce.sh --synthetic

test:
	pytest -q

docker-train:         ## Deliverable 1 inside Docker
	docker build -f docker/Dockerfile.train -t selfheal-train .
	docker run --rm -v "$(CURDIR)":/app -e KAGGLE_USERNAME -e KAGGLE_KEY -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY selfheal-train

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

benchmark:            ## train + benchmark the recovery controllers (preliminary)
	python -m selfheal.benchmark

up:                   ## full local stack (MLflow, API, Prometheus, Grafana, dashboard)
	docker compose up -d --build

down:
	docker compose down
