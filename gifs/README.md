# Short clips for submission (GIF)

Three short clips from our own recordings. Faces are blurred (the upper part of the camera image).

| File | What it shows |
|---|---|
| `1_training_cornerA.gif` | **Training data.** Corner A, weak-lamp condition on the gray tile floor (session `20261029_1638_hallA_S1`, approach 1), raw camera footage with the 4 × 4 floor grid in yellow. The bar at the bottom shows how frames are labeled: label 0 while nobody is coming, label 1 in the last 1 s before the person is first visible, and not used while walking or once the person is visible. |
| `2_evaluation_unseen_cornerC.gif` | **Evaluation on an unseen corner.** Corner C (recording folder `20261127_213959_hallA_live_P3`; the folder name says hallA, but it is the third corner), replayed on the live detector screen with the final system (RF Final = locked v2 model + the alarm rule added after seeing results). The alarm fires about 2 s before the person is first visible (alarm at 143.5 s, first visible at 145.6 s after the recording start). |
| `3_distractor_walker_next_to_grid.gif` | **Distractor (failure case).** Corner A, a visible person walks next to the floor grid while a hidden person approaches (session `20261124_215124_hallA_live_R6d`). Their own shadow swings the floor brightness, and the detector gives no warning for this approach (no alarm in the full replay of this recording). |
