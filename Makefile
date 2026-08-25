# Convenience targets. `make setup` then `make app` is the whole first run.
.PHONY: setup data app api test eval docker clean

setup:            ## install dependencies and build the warehouse
	pip install -r requirements.txt
	python data/generate_data.py
	python -m datasage.warehouse

data:             ## regenerate the synthetic dataset and rebuild the warehouse
	python data/generate_data.py
	python -m datasage.warehouse

app:              ## run the Streamlit dashboard on :8501
	streamlit run app/streamlit_app.py

api:              ## run the FastAPI service on :8000
	uvicorn api.main:app --reload --port 8000

test:             ## run the unit tests
	pytest tests/ -v

eval:             ## score the pipeline against the 50-question set
	python eval/run_eval.py --json eval/results.json

docker:           ## build and run the container
	docker compose up --build

clean:
	rm -rf data/raw data/*.duckdb .pytest_cache __pycache__ */__pycache__
