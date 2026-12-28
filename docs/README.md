# From bounding boxes to identities

### A practical course in Kalman filtering and multi-object tracking

A detector reports a person at horizontal position 150, then at 160. In the next image the detector finds nothing. Where should we look? If two people reappear, how do we decide which one was moving to the right?

The first question is about **estimation**. The second is about **association**. This book builds both systems from the same sequence of measurements. By the end you can explain a change in identity by examining the predicted box, the candidate matches and the track's history.

## Volume I · Build the tracker

| Chapter | Guiding question | What you build |
|---|---|---|
| [Part 1 · State and measurements](Part1.md) | What can one image tell us? | An eight-dimensional state |
| [Part 2 · Motion prediction](Part2.md) | How does time enter the model? | A transition matrix |
| [Part 3 · Uncertainty](Part3.md) | How can a stationary estimate become less certain? | Covariance propagation and configuration |
| [Part 4 · Correction](Part4.md) | How does a position measurement teach us velocity? | A full predict–correct cycle |
| [Part 5 · Seeing the estimate](Part5.md) | What happens when observations disappear? | Box reconstruction and a three-panel experiment |
| [Part 6 · Identity](Part6.md) | When does an object earn or lose an ID? | A track with a lifecycle |
| [Part 7 · Association](Part7.md) | Who gets a detection when tracks compete? | Class-aware, one-to-one matching |
| [Part 8 · Multiple objects](Part8.md) | What survives an occlusion? | A session loop, persistent IDs and trails |

## Volume II · [MLX integration](mlx_integration/README.md)

The second volume restarts the numbering. [Part 1](mlx_integration/Part1.md) connects the tracker to the framework and tests the plugin. [Part 2](mlx_integration/Part2.md) runs a YOLOX detector on video, displays IDs and recovers trajectories from saved observations.

## How to study

You should be comfortable with Python classes, lists and coordinates. The derivations introduce the matrix operations as they appear. The first volume uses synthetic data throughout. You can complete its numerical work on a CPU without weights, a video or a display.

Choose one path through the listings.

- **Build from scratch.** Work in an empty study directory. Follow the file instructions in order. Indented method listings belong inside the named class. Keep existing methods unless a step replaces one.
- **Explore this checkout.** The linked implementations already contain the finished code. Skip the file edits and run each checkpoint from the project root. Use a fresh Python process after edits so you import the new definitions.

A **checkpoint** is a runnable experiment. In the Python shell paste one complete checkpoint at a time. For multiline loops or blank lines inside functions, a reliable alternative is to save the block as `check.py` in the study root and run `python check.py` in the activated environment. Predict the output before running it. Each problem set includes a collapsible answer or grading criterion. Keep a lab notebook with the parameters, expected outcome, observed values and a short explanation of discrepancies.

## The question behind each frame

For a single object, the filter asks how much to revise a prediction after seeing a noisy box. For a group, we must first decide which box is evidence about which object. A precise correction based on the wrong person's box can make an identity switch worse. That distinction explains why a good estimator can still be part of a poor tracker.

| Term | In this book |
|---|---|
| Detection | A box and its category and score from one image |
| Prediction | A state advanced through time before the current measurement is applied |
| Innovation | The measured geometry minus the predicted geometry |
| Association | A one-to-one correspondence between selected predictions and detections |
| Track | A session-local identity with a filter and a lifecycle |
| Occlusion | Loss of visibility. In experiments we simulate its effect by withholding detections. |
| Trajectory | A time-ordered record of positions, with a distinction between observations and predictions |

## Notation at a glance

| Symbol | Shape | Meaning |
|---|---|---|
| $x$ | 8 × 1 | Estimated center, size and their rates |
| $z$ | 4 × 1 | Measured center and size |
| $F$, $H$ | 8 × 8, 4 × 8 | Motion and observation maps |
| $P$, $Q$ | 8 × 8 each | State error covariance and added process noise |
| $R$, $S$ | 4 × 4 each | Measurement noise and innovation covariance |
| $K$ | 8 × 4 | Innovation-to-state correction map |

A superscript $-$ denotes the prediction before using the current measurement. A superscript $+$ denotes the estimate after correction. Geometry is in pixels, time is in processed frames and boxes use continuous edge coordinates throughout.

## Study plan and assessment

| Milestone | Evidence to collect |
|---|---|
| After Part 2 | Derive a two-step prediction and check the predicted edges by hand. |
| After Part 4 | Explain how the velocity changes with no direct velocity sensor. Reproduce the numerical checkpoint. |
| After Part 5 | Submit paired error measurements before, during and after a gap. |
| After Part 8 | Trace an identity across a disappearance. Diagnose one failure using candidate overlaps, the age budget and the frame history. |
| After Volume II | Show a saved observation, identify the originating frame and explain which internal states the file cannot reproduce. |

For a final report, give the research question, inputs, model assumptions, procedure, quantitative result and one limitation. Include enough configuration and seed information for a classmate to reproduce the result.

[Begin with Part 1 →](Part1.md)
