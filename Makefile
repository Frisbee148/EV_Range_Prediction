PYTHON := $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)

.PHONY: test data physics train smoke-train eval dev backend frontend test-backend

dev:
	$(PYTHON) run_dev.py

backend:
	$(PYTHON) -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

frontend:
	cd frontend && npm run dev

test-backend:
	$(PYTHON) -m pytest backend/tests -v

test:
	$(PYTHON) -m pytest tests -q

physics:
	$(PYTHON) scripts/validate_physics_tum.py

data:
	$(PYTHON) scripts/build_sumo_dataset.py

smoke-train:
	$(PYTHON) -m src.training.trainer --model A --epochs 5 --warmup-epochs 2 --soc-k 10 --ablation-fraction 0.1 --run-id smoke_A
	$(PYTHON) -m src.training.trainer --model B --epochs 5 --warmup-epochs 2 --soc-k 10 --ablation-fraction 0.1 --run-id smoke_B

train:
	$(PYTHON) -m src.training.trainer --config configs/training.yaml

eval:
	$(PYTHON) scripts/run_experiments.py --config configs/experiments/e9_param_sensitivity.yaml
