# Data

Brightness logs and labels recorded by the team at real corridor corners (webcam, 1280x720, 30 fps). **Videos are not included** (people's faces).

- `hallA_sessions/` — the 7 main-corner sessions (2 floors x 3 lighting levels, 120 approaches): `frames*.csv` (per-frame mean brightness of the 16 floor cells and the reference patch), `events.csv` (key presses: trial start, disturbance, ...), `session.json` (camera settings, floor-grid coordinates), `labels_*.csv` (first-appearance frame of each approach), `people.csv` (when people were visible).
- `live_tests/` — free recordings used as unseen test data (corners A–D, distractor scenes, staged failure cases): `frames.csv`, `live_scores.csv`, `events.csv`, `session.json`, `free_*.csv`.
- `labels/` — human labels per session.
- Corners in folder names: `hallB` = corner B, `hallA_live_P3` = corner C (recorded with the corner-A grid file `roi_hallA.json`), `hallD` = corner D; all other folders are corner A.
- Walker names in `session.json` and `trials.csv`: 규호, 우주 and 진석 are team members (KyuHo Kim, WooJoo Kim, JinSeok Seo); 승호 is a friend who walked in the two `hallA_sessions` S1 and S2 and is not a team member.
- The 90-minute empty-corridor recordings are not included.
