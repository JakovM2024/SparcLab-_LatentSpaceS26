# DINO-WM pipeline with the wm2 recipe (see run_wm2_pipeline.sh, which also gates on the world-model check).
# Pass other flags by calling the scripts directly.
PY ?= venv/bin/python
WM ?= data/models/dynamics_wm2.pt
NAME ?= wm2

collect:
	mkdir -p data/trajectories
	$(PY) data_collectionINVP.py

# `make collect` uses the default timing = the OAK-1 rig (30 FPS, physics at 300 Hz).
# Legacy 50 Hz datasets (everything before 2026-12-02), in their own folder:
collect_50hz:
	$(PY) data_collectionINVP.py --dt 0.02 --substeps 1 --out-dir data/trajectories_50hz

# small held-out noisy-PD set in data/demo (separate seed, does not touch training data)
collect_demo:
	$(PY) -c "import numpy as np; from data_collectionINVP import get_data; get_data('noisy_pd', np.random.default_rng(1), n_episodes=10, out_dir='data/demo')"

# frozen DINOv2 patch tokens for every frame -> data/dino_tokens (~3.7 GB)
cache:
	$(PY) cache_features.py

train_dynamics:
	mkdir -p data/models
	$(PY) train_dynamics.py --ar-steps 8 --out $(WM) --run-name $(NAME)

check_wm:
	$(PY) check_dino_wm.py --model $(WM) --run-name $(NAME)_check --save data/runs/dyn_$(NAME)_check.png

train_margin:
	$(PY) train_margin.py --wm-path $(WM) --lr 1e-4 --hidden-size 512 --bound 1 \
	    --hinge-delta 0 --lambda-hinge 1 --lambda-rank 0.1 --lambda-gp 10 --beta 0.1 \
	    --out data/models/margin_$(NAME).pt --run-name $(NAME)

train_value:
	$(PY) train_value.py --wm-path $(WM) --margin data/models/margin_$(NAME).pt --margin-hidden 512 --margin-bound 1 \
	    --horizon 16 --buffer-size 100000 --target-noise 0 --policy-delay 1 --explore-std 0.1 \
	    --out-prefix data/models/value_$(NAME) --run-name $(NAME)

compare_gt:
	$(PY) compare_ground_truth.py --wm-path $(WM) --prefix data/models/value_$(NAME) \
	    --margin data/models/margin_$(NAME).pt --run-name $(NAME)

safety_filter:
	$(PY) safety_filter.py --wm-path $(WM) --prefix data/models/value_$(NAME) --n-samples 25 \
	    --run-name $(NAME) --plot data/runs/filter_$(NAME).png

diagnose:
	$(PY) diagnose_policy.py --wm-path $(WM) --prefix data/models/value_$(NAME) --margin data/models/margin_$(NAME).pt \
	    --margin-hidden 512 --margin-bound 1 --horizon 16 --n-samples 25 \
	    --run-name $(NAME) --plot data/runs/diag_$(NAME).png

.PHONY: collect collect_50hz collect_demo cache train_dynamics check_wm train_margin train_value compare_gt safety_filter diagnose
