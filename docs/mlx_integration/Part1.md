# Integration Part 1 · Build and verify an external plugin

**Learning goals.** Translate a detection into the standalone representation, take immutable snapshots of mutable tracks and test the same factory that the CLI uses.

## 1.1 Establish an importable environment

Work from the directory containing `kalman_tracker/`. Use one of the two shell setups below. The [activation script](../../activate-env.sh) assumes a local MLX checkout in `~/workspace/mlx` with its Python environment in `env/`. On that layout run the following in Bash.

```bash
source ./activate-env.sh
```

If your layout differs or you built the book in a separate study directory, activate an environment containing the MLX project dependencies. Point `MLX_ROOT` at the directory containing its `mlx/` package. This alternative keeps the study directory first so an existing copy of the plugin cannot shadow it.

```bash
export MLX_ROOT="$HOME/workspace/mlx"
source "$MLX_ROOT/env/bin/activate"
export PYTHONPATH="$PWD:$MLX_ROOT${PYTHONPATH:+:$PYTHONPATH}"
```

For a fresh environment, use the project's setup instructions. With an available MLX checkout, a compatible Python environment and Git installed, `python -m pip install -e "${MLX_ROOT}[object-detection-libreyolo]"` installs the project with the provider used in Part 2. A source path alone does not install dependencies.

Verify the package locations before proceeding.

```bash
python -c "import mlx, kalman_tracker; print(mlx.__file__, kalman_tracker.__file__)"
python -m mlx --mode track --action ls-trackers
```

The list shows registered aliases. A plugin referenced directly as `module:ClassName` need not appear there.

## 1.2 Read the contract from the outside in

| Interface | Inputs | Outputs |
|---|---|---|
| Framework plugin | Keyword arguments `frame_index`, `detections`, optional `frame` | One `TrackingFrameResult` |
| Standalone tracker | Sequential index and list of `Detection` values | Tuple of live `Track` references |
| Session cleanup | `reset()` | Clears counters and tracks |

MLX uses a structural protocol. Implement the methods with the required keyword names. The loader checks the signatures it can inspect. The per-frame command checks actual result types, frame alignment and positive built-in Python integer IDs. The result model rejects duplicate IDs in one frame. A successful import alone tells us little about the first nonempty result.

## 1.3 Translate both directions

Create [kalman_tracker/mlx_plugin.py](../../kalman_tracker/mlx_plugin.py) using the following three listings in order. Leave the standalone files intact.

```python
from collections.abc import Sequence

import numpy as np

from mlx.modes.object_detection.tracking.models import (
    BoundingBox,
    TrackingDetection,
    TrackingFrameResult,
    TrackResult,
    TrackStatus,
)

from .config import KalmanFilterConfig
from .detection import Detection
from .track import Track
from .tracker import KalmanTracker

def to_detection(
    detection: TrackingDetection,
) -> Detection:
    return Detection(
        bounding_box=detection.bounding_box.as_xyxy(),
        class_id=detection.class_id,
        confidence=detection.confidence,
        label=detection.label,
    )

def to_result(track: Track) -> TrackResult:
    return TrackResult(
        track_id=track.track_id,
        bounding_box=BoundingBox(*track.bounding_box),
        confidence=track.confidence,
        class_id=track.class_id,
        label=track.label,
        status=TrackStatus(track.status.value),
        hits=track.hits,
        missing_frames=track.missing_frames,
        last_seen_frame=track.last_seen_frame,
    )
```

The incoming `BoundingBox.as_xyxy()` returns four edges in the order our algorithm expects. The reverse conversion unpacks the tuple into a new `BoundingBox`. No rounding occurs.

`TrackStatus` here comes from MLX. Reconstructing it from the internal enum's string value gives downstream consumers the correct enum member. Deleted tracks are already removed before conversion. For a lost track, preserve the old `last_seen_frame` and confidence. Substituting the current frame would claim a fresh observation.

A `TrackResult` is an immutable value. Copying its fields now prevents a later correction from rewriting an earlier frame's geometry. The Kalman matrices remain private to each live track.

## 1.4 Translate configuration once

Append the plugin class and its constructor.

```python
class MLXKalmanTracker:
    def __init__(
        self,
        *,
        iou_threshold: float = 0.3,
        min_hits: int = 3,
        max_age: int = 30,
        kalman: dict | None = None,
    ):
        if kalman is None:
            kalman = {}

        if not isinstance(kalman, dict):
            raise ValueError(
                "kalman must be a JSON object."
            )

        kalman_config = KalmanFilterConfig(**kalman)

        self._tracker = KalmanTracker(
            iou_threshold=iou_threshold,
            min_hits=min_hits,
            max_age=max_age,
            kalman_config=kalman_config,
        )
```

The factory reads a JSON object and calls the plugin class with the object's entries as keyword arguments. The constructor converts the nested `kalman` object into the frozen configuration from Volume I. The tracker constructs its own `TrackConfig`. Creating the tracker here keeps its filters alive across calls.

For a fresh build, create `config.json` beside the package. For the existing checkout inspect [config.json](../../config.json) before changing anything. The following baseline matches the Python defaults. A local run may override them.

```json
{
  "iou_threshold": 0.3,
  "min_hits": 3,
  "max_age": 30,
  "kalman": {
    "initial_geometry_variance": 10.0,
    "initial_velocity_variance": 1000.0,
    "geometry_process_variance": 1.0,
    "velocity_process_variance": 0.01,
    "measurement_variance": 1.0
  }
}
```

A budget of 300 instead of 30 allows ten times as many missing frames. It does not improve the precision of a long prediction. Use finite nonnegative variances and a positive measurement variance. JSON numbers must be numeric values, not quoted strings. The configuration dataclass does not enforce all these constraints.

## 1.5 Process one frame and release session state

Append the methods inside `MLXKalmanTracker`.

```python
    def update(
        self,
        *,
        frame_index: int,
        detections: Sequence[TrackingDetection],
        frame: np.ndarray | None = None,
    ) -> TrackingFrameResult:
        observations = [
            to_detection(detection)
            for detection in detections
        ]

        tracks = self._tracker.update(
            frame_index=frame_index,
            detections=observations,
        )

        return TrackingFrameResult(
            frame_index=frame_index,
            tracks=tuple(
                to_result(track)
                for track in tracks
            )
        )

    def reset(self) -> None:
        self._tracker.reset()
```

The optional image supports algorithms that use appearance. Our filter only consumes detections. Forward empty collections so prediction and expiration continue. Return the exact frame number supplied by the caller. In the generator, `track` is one object and `tracks` is the entire collection. A typo here may remain hidden until the first nonempty frame.

The framework's command increments its counter before invoking the plugin. If processing fails, reset the command before restarting a sequence. Calling only the inner tracker’s `reset()` would leave the outer counter ahead.

## 1.6 Checkpoint · Load the plugin and process a session

Run the following in a fresh Python session from the project root. This test needs neither detector weights nor video. It assumes the baseline `min_hits=3` and a missing-frame budget of at least one.

```python
from mlx.modes.object_detection.tracking.command import RunTrackByDetectionCommand
from mlx.modes.object_detection.tracking.models import (
    BoundingBox, TrackingDetection, TrackStatus,
)
from mlx.modes.object_detection.tracking.registry import CreateTrackingAlgorithm

plugin = CreateTrackingAlgorithm(
    tracker="kalman_tracker.mlx_plugin:MLXKalmanTracker",
    config_path="./config.json",
).execute()
command = RunTrackByDetectionCommand(algorithm=plugin)

def person(x):
    return TrackingDetection(bounding_box=BoundingBox(x, 50, x + 100, 250),
                             confidence=0.95, class_id=0, label="person")

frames = [[0, 200], [210, 10], [20, 220], [230], [40, 240]]
history = []
try:
    for edges in frames:
        result = command.execute(detections=[person(x) for x in edges])
        history.append(result)
        print(result.frame_index, [(t.track_id, t.status.value) for t in result.tracks])
    assert history[0].tracks[0].hits == 1
    assert history[0].tracks[0].bounding_box.x1 == 0
    assert history[2].tracks[0].status is TrackStatus.CONFIRMED
    missing = history[3].tracks[0]
    assert missing.status is TrackStatus.LOST and missing.last_seen_frame == 3
    recovered = history[4].tracks[0]
    assert recovered.track_id == 1 and recovered.status is TrackStatus.CONFIRMED
    assert round(recovered.bounding_box.x1) == 40
    assert command.execute(detections=[]).frame_index == 6
    command.reset()
    fresh = command.execute(detections=[person(100)])
    assert fresh.frame_index == 1 and fresh.tracks[0].track_id == 1
finally:
    command.reset()
```

Frames 1 and 2 should contain two tentative tracks. Frame 3 confirms both. Frame 4 retains ID 1 as lost while ID 2 stays confirmed. Frame 5 restores ID 1. The first stored snapshot still has one hit. That is the property a recorder needs.

## Exercises

1. **Contract failure.** Why would a plugin with `update(self, detections)` fail even if its mathematical operations were correct?
2. **Negative test.** In a separate factory call replace `config_path` with `options={"kalman": []}`. Identify the layer that detects the error and the error the command exposes.
3. **Session isolation.** Reuse one command for two independent sequences. Verify each starts at frame and track ID 1. Design a key that lets a database distinguish these identities.
4. **Snapshot test.** Save a result, then advance the tracker until the track expires. Verify that the old result still has the original edges, status and hit count.

<details>
<summary>Check your reasoning</summary>

1. The framework supplies `frame_index` and `frame` by keyword. The plugin must accept both even if it ignores the image.
2. The plugin raises `ValueError` for a list. The factory translates constructor failures into `MLXUserError`. Use either injected options or a file for a single call.
3. Reset the command between sequences. A recording layer can use `(session_id, track_id)` and add the frame number for individual points. The plugin does not generate a session UUID.
4. Keep a `TrackingFrameResult`, then send more than `max_age` consecutive empty frames. Check the new result is empty and the old snapshot still describes the original observation.

</details>

[Integration contents](README.md) · [Part 2 · Video laboratory →](Part2.md)
