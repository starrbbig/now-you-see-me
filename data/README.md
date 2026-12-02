# Data

Brightness logs and labels recorded by the team at real corridor corners (webcam, 1280x720, 30 fps). **Videos are not included** (people's faces).

- `hallA_sessions/` — the 7 main-corner sessions (2 floors x 3 lighting levels, 120 approaches): `frames*.csv` (per-frame mean brightness of the 16 floor cells and the reference patch), `events.csv` (key presses: trial start, disturbance, ...), `session.json` (camera settings, floor-grid coordinates), `labels_*.csv` (first-appearance frame of each approach), `people.csv` (when people were visible).
- `live_tests/` — free recordings used as unseen test data (corners A–D, distractor scenes, staged failure cases): `frames.csv`, `live_scores.csv`, `events.csv`, `session.json`, `free_*.csv`.
- `labels/` — human labels per session.
- The 90-minute empty-corridor recordings are not included yet.
