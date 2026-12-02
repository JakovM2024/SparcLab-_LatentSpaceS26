collect:
	mkdir -p data/trajectories
	python3 data_collectionINVP.py

# same datasets at the OAK-1 rig's timing (30 FPS, physics at 300 Hz). Writes to its own folder; the
# training scripts read data/trajectories, so move it there (after backing up the 50 Hz set) to train on it.
collect_oak30:
	python3 data_collectionINVP.py --dt 0.0333333 --substeps 10 --out-dir data/trajectories_oak30

# small held-out noisy-PD set in data/demo (separate seed, does not touch training data)
collect_demo:
	python3 -c "import numpy as np; from data_collectionINVP import get_data; get_data('noisy_pd', np.random.default_rng(1), n_episodes=10, out_dir='data/demo')"

train:
	mkdir -p data/models
	python3 train_WM.py

train_dynamics:
	mkdir -p data/models
	python3 train_dynamics.py

visualize:
	python3 visualize.py

visualize_dynamics:
	python3 visualize_dynamics.py

train_margin:
	mkdir -p data/models
	python3 train_margin.py

visualize_margin:
	python3 visualize_margin.py

train_value:
	mkdir -p data/models
	python3 train_value.py

visualize_value:
	python3 visualize_value.py

safety_filter:
	python3 safety_filter.py

all: collect train train_dynamics visualize
