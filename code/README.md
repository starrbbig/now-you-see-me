# Code

Python code for recording, labelling, feature extraction, training and evaluation (comments are partly in Korean).

- `recorder/` — webcam recorder (`recorder.py`), live detector (`live_detect.py`), labelling tool (`label_tool.py`), causal feature extractor (`features.py`), threshold / logistic / random-forest scoring (`eval_m0.py`, `m1.py`, `m2.py`, `m1nl.py`), evaluation of free recordings (`free_eval.py`), floor-grid files (`roi_*.json`), trained models, `requirements.txt`.
- `final/v2/` — final system (feature extractor with baseline restore and update hold: `features_int.py`), evaluation (`run_int.py`, `unseen_eval.py`, `unseen_p2s.py`, ...), logs and locked models in `out/` (the final model is `out/v2nb8/model_all.joblib`).
- `final/robot_stop/`, `final/learning_curve/` — archived simulation and learning-curve scripts (paths replaced with `<repo>` / `<scratch>`; not runnable as is).

Install: `python -m pip install -r recorder/requirements.txt`. Recorded data are in `../data/`; scripts expect session folders under `C:\shadow_data` by default.
