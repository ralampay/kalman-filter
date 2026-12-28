# Volume II · Integrating a tracker with MLX

Here **MLX** means the [computer-vision CLI](https://github.com/ralampay/mlx) that provides `python -m mlx --mode track`. Start with a working [standalone tracker](../Part8.md). This volume has its own chapter numbers.

| Chapter | Question | Deliverable |
|---|---|---|
| [Part 1 · Plugin contract](Part1.md) | How can the framework use our algorithm without owning it? | An external adapter, configuration and synthetic contract test |
| [Part 2 · Video laboratory](Part2.md) | Which identities are observed, displayed and saved? | A YOLOX run, artifact checks and an experiment with identity continuity |

## The boundary

```text
Video → detector → TrackingDetection → plugin → Detection
                                                  ↓
                                standalone tracker and filters
                                                  ↓
Display and writers ← TrackingFrameResult ← snapshots of Track
```

The framework owns the video session, frame counter, detector, renderer and output files. The external algorithm owns association, filter state and integer ID allocation. The plugin translates between them. A different detector can therefore use the same tracker if its provider supplies normalized detections.

For the framework's implementation, consult `ARCHITECTURE.md` and `mlx/modes/object_detection/tracking/` in your MLX checkout. The most relevant files are `protocols.py`, `models.py`, `registry.py`, `command.py`, `session.py` and `presentation.py`. The lab requires no edits there.

[Book contents](../README.md) · [Begin the integration →](Part1.md)
