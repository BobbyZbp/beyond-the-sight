# Beyond the Sight: A Look-Away World Model that Predicts What the Camera Did Not See

Bopeng (Bobby) Zhang, Cornell University. Course project, Cornell CS 6672, December 2026.

Report: [`report/beyond_the_sight.pdf`](report/beyond_the_sight.pdf)

This repository holds the project's own scripts and result tables. The particle filter, the data harness, the core of the scene-memory renderer, the first read-out module that `code/readout4.py` builds on and the video-model call that `code/e3_curve.py` imports come from earlier code bases that are not part of this release, and the test-set pipeline and the test-set tables are not included. The dataset and model weights are not included either, and paths are absolute paths on the cluster where the work ran. So the scripts do not run as they stand, and the tables here do not by themselves reproduce the report's test-set numbers.

## What this is

A camera watches a ball roll toward bowling pins and turns away just as the ball meets them. When it turns back, some pins lie on the table and the rest stand where they were. A world model that keeps the scene in memory should return that view, so it must work out from a few frames which pins were hit while nobody looked. On 126 real GS Physics recordings, five video models from three families are at or below chance at this, even when told the pins are hit: prompts and tuning on real footage change how much moves, not which pins move. We keep a small object state beside the visual memory. From the frames before the turn we estimate each object's pose and motion, roll 1,000 such estimates forward with physics, let a small classifier (the selector) choose up to four distinct futures, and draw each by moving the objects inside the remembered scene.

## Method

1. **Perceive.** A particle filter with 1,000 particles estimates every object's pose and motion at the turn. It is fitted to the dataset's 3D pose estimates of the objects in the look frames and simulated with PyBullet.
2. **Imagine.** Physics rolls every particle forward through the time the camera is away. Each rollout is one candidate future; its outcome is the set of objects it moves.
3. **Select.** The selector is a logistic classifier with three inputs per object not seen moving: the share of rollouts that move it, its distance to the nearest object seen moving, and the number of frames left until the return. It is fitted across 5 folds split by table layout, so no recording is scored by a model fitted on its own layout. The sampler then keeps up to K=4 distinct outcomes.
4. **Render.** The scene memory stores coloured surface points for the background and each object, built from all calibrated cameras up to the turn. It draws a future by moving each object's points to its predicted pose and projecting the scene into the returning camera. No video model is used here.

The short look ends when the ball meets the pins (3 frames); the long look ends two frames later (5 frames). A pin moved if its pose at the return differs from its pose at the turn by more than 2 cm or 45 degrees of tilt. One fixed read-out turns each returned frame into a call per pin, for our renders and for the video models alike.

## Results

The development set is 126 bowling recordings with 1,007 pins, of which 399 moved. The sealed test set holds the 47 of 80 drawn bowling recordings that pass the selection rule used for development (360 pins); it was opened once and scored under hypotheses written beforehand. H is the hit rate, F the false-alarm rate, and d' the sensitivity (zero at chance), with 95 % bootstrap intervals over recordings. From Table 1 of the report:

| | dev H, short look | dev F, short look | dev d', short look | test d', short look | dev d', long look |
|---|---|---|---|---|---|
| real returned frames (read-out error) | 0.99 | 0.03 | 4.28 [3.95, 4.90] | 4.08 [3.64, 4.70] | 4.28 |
| base video model (VACE-1.3B) | 0.10 | 0.10 | 0.03 [-0.11, 0.17] | 0.01 [-0.17, 0.20] | 0.47 |
| last-frame copy | 0.00 | 0.00 | 0.12 [0.08, 0.17] | 0.06 [-0.01, 0.12] | 2.79 |
| physics without the selector | 0.48 | 0.26 | 0.59 [0.39, 0.78] | 0.58 [0.27, 0.89] | 1.37 |
| ours (first future) | 0.60 | 0.18 | 1.15 [0.97, 1.34] | 1.11 [0.81, 1.42] | 1.73 |

One of our 4 futures moves exactly the pins that really moved in 33 % of development recordings at the short look; the base video model, sampled 4 times, does so in 4 %. On the test set the two reach 19 % and 0 % at the short look, and 49 % and 4 % at the long look.

The inputs differ: our method takes the object poses of the look frames from the dataset's 3D pose estimates and renders from the pixels of all calibrated cameras up to the turn, while the video models see only the pixels of one view.

Where it loses. At the short look on development our method calls 0.18 of the resting pins moved, against 0.10 for the base video model. At the long look, copying the last look frame beats every method (d' 2.79 against our 1.73 on development).

## Repository layout

- `code/` the scripts that ran on the cluster: physics, selector, sampler, scene-memory renders, video-model baselines, read-out, scoring, figures.
- `tables/` the result tables (CSV) the scripts wrote; `tables/postfix/` and `tables/night/` hold the development tables the report uses. The top-level `R1_*`, `R2_*`, `R3_*` and `ablations.csv` are earlier versions and differ from the `tables/postfix/` copies the report uses. The report also reads the top-level `cube2_state_rows.csv`, `k1_cube_support.csv`, `k1b_ranker.csv`, `k2_resolution.csv`, `k2b_resolution.csv` and `k2b_joint.csv`.
- `report/` the report, `report/beyond_the_sight.pdf`.

For the public copy, a few housekeeping scripts and older demo scripts were left out, another user's account name and the instructor's name were replaced, and comment text that wrongly said a person had labelled frames was corrected.

Main scripts:

- `code/egb.py` builds the selector's per-object features (share of rollouts that move an object, distance to the nearest object seen moving, frames left) and fits the logistic classifier, cross-fitted over the 5 layout folds.
- `code/sys_belief_m.py` is the sampler: future 1 plus the heaviest particle of each further outcome, ranked by the mass of Eq. 1 in the report, up to four distinct futures.
- `code/t0m_batch.py` draws the scene-memory return pictures of futures 2 to 4 (future 1's picture comes from an earlier run of the same renderer, `code/t0_batch.py`), with the memory built only from frames up to the end of the look.
- `code/readout4.py` is the read-out: a hand-made image rule that calls each pin standing, moved, or gone or altered.
- `code/e3_curve.py` generates the base video model (VACE-1.3B) continuations from one camera's look frames.
- `code/results_r123.py` scores the development recordings and writes the result tables `R1_which_objects_fall.csv`, `R2_coverage.csv`, `R3_looks_real_stays_honest.csv` and `ablations.csv` (the versions in `tables/postfix/` are the ones the report reads).
- `code/cube2_belief.py` applies the bowling selector and the sampler unchanged to the cube-stack recordings.
- `code/report2_numbers.py` turns the tables into the numbers printed in the report (one macro each) and writes `tables/night/report2_numbers_provenance.csv`, which gives the file, row and column of every number. It also reads files that are not in this folder: the test-set tables, a cube score file and two project files.

## Data and licence

The data is GS Physics (Hugging Face: `chkim403/gs_physics`, CC BY-NC 4.0). It is not redistributed here. Cite the dataset as:

> Chanho Kim, Suhas V. Sumukh, and Li Fuxin. Learning a particle dynamics model with real-world videos. In CVPR Findings, 2026.

Licence for the code: to be added by the author.

## Limits

The main limits the report states:

- The inputs are not the same: the method uses the dataset's 3D pose estimates and all calibrated cameras, the video models one view of pixels.
- The method raises more false alarms than the base video model (0.18 against 0.10 of resting pins at the short look, development).
- At the long look a last-frame copy separates moved from resting pins better than the method.
- The 1,000 rollouts contain the real outcome in 91 % of development recordings at the short look, yet the 4 chosen futures reach a state coverage of only 37 %. Nothing we tried picks the real outcome out more often.
- On pins not yet moving at the short look (development, exploratory), a plain classifier on the ball line and pin layout, with no simulation, ranks pins as well as the rollouts (area under the ROC curve 0.80 for both; the selector 0.81).
- The selector's gains in false alarms and coverage on development did not hold on the test set; there physics without the selector reaches a frame coverage of 26 % against our 19 %.
- The physics slides pins without toppling them: on the test set 0.34 of the pins our first future moves end standing, against 0.07 of the pins that really moved.
- Two blind AI labellers saw 0.47 of the truly moved pins displaced or lying in our returned frames, against 0.92 in the real frames.
- On cube stacks (development part, 108 recordings, scored on predicted states only) the method is mixed: the last-frame copy separates moved from resting cubes better at the long look (2.21 against 1.34), and at the short look the method predicts almost no motion (hit rate 0.27, although 74 % of the cubes move). The 70 sealed cube recordings remain unopened.
- The read-out's thresholds were chosen on development frames labelled blind by AI agents. Every blind label in the report comes from an AI agent, not from a person.

## Use of AI

AI agents built on Claude did most of the hands-on work under the author's written orders, including the code in this folder. See the section "How You Used AI" in the report for what they did and how the results were checked.

## Citation

```bibtex
@misc{zhang2026beyond,
  title  = {Beyond the Sight: A Look-Away World Model that Predicts
            What the Camera Did Not See},
  author = {Zhang, Bopeng},
  year   = {2026},
  note   = {Course project, CS 6672, Cornell University}
}
```
