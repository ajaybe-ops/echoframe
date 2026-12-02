PYTHON ?= python

.PHONY: install test eval demo api dashboard generate-data clean

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest

eval:
	$(PYTHON) -m pytest tests/test_metrics.py -q

demo:
	$(PYTHON) scripts/demo.py --reset

api:
	$(PYTHON) -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py

generate-data:
	$(PYTHON) scripts/generate_labeled_pairs.py --pairs 22 --seed 7 --force

clean:
	rm -rf .pytest_cache data/evidence data/snapshots data/masks
