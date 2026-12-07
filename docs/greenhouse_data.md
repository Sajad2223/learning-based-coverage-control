# Greenhouse Data Format

## Overview

The greenhouse data integration (Phase 5) is the application headline of this
codebase.  All user data goes into `data/raw/` and is consumed by
`GreenhouseDataset` and the preparation pipeline.

## Directory Structure

```
data/raw/
├── greenhouse_layout.yaml          (or .json)
├── events/
│   └── <experiment_id>/
│       ├── events.csv              ← REQUIRED
│       └── metadata.json           ← optional
└── environmental/                  ← optional continuous sensor data
    └── <experiment_id>/
        └── *.csv
```

## greenhouse_layout.yaml

Full schema:

```yaml
name: my_greenhouse       # string identifier
type: greenhouse_2d       # or greenhouse_3d_tiered
geometry:
  width_meters: 20.0      # total X dimension
  height_meters: 10.0     # total Y dimension
  num_rows: 8             # number of crop rows
  row_spacing_meters: 1.0
  aisle_width_meters: 1.5
  row_length_meters: 18.0
  row_start_x_meters: 1.0
  equipment_stations:
    - [0.5, 5.0]          # [x, y] of each station
  grid_resolution: 0.25   # metres between grid nodes
```

For 3D tiered greenhouses:

```yaml
type: greenhouse_3d_tiered
geometry:
  width_meters: 20.0
  depth_meters: 10.0
  num_tiers: 3
  tier_height_meters: 2.0
  shaft_locations:
    - [2.0, 5.0]
    - [18.0, 5.0]
  shaft_radius_meters: 0.5
  num_rows_per_tier: 8
  row_spacing_meters: 1.0
  row_length_meters: 18.0
  grid_resolution: 0.5
```

You can also provide explicit row geometry:

```yaml
geometry:
  rows:
    - start: [1.0, 1.5]
      end: [19.0, 1.5]
    - start: [1.0, 2.5]
      end: [19.0, 2.5]
  sensors:
    - {x: 0.5, y: 5.0}
```

## events.csv

Minimum required columns:

| Column      | Type    | Notes                                     |
|-------------|---------|-------------------------------------------|
| event_id    | string  | Unique per experiment                     |
| timestamp   | float or ISO-8601 | Seconds since Unix epoch, or ISO-8601 |
| x_meters    | float   | East position (metres)                    |
| y_meters    | float   | North position (metres)                   |

Optional columns (default to None/unknown if absent):

| Column       | Type  | Notes                          |
|--------------|-------|--------------------------------|
| z_meters     | float | Height (for 3D environments)   |
| event_type   | str   | e.g. `"growth_anomaly"`        |
| severity     | float | [0, 1]                         |
| source_sensor| str   | Sensor identifier              |
| confidence   | float | [0, 1]                         |

**Validation errors** produce messages like:

```
data/raw/events/exp_001/events.csv: missing required columns: {'x_meters'}
Found columns: ['event_id', 'timestamp', 'y_meters', 'z_meters']
Hint: see data/README.md for the expected schema.
```

## metadata.json

```json
{
  "experiment_id": "exp_001",
  "date_start": "2024-01-15",
  "date_end": "2024-02-15",
  "treatment": "LED_full_spectrum",
  "cultivar": "Butterhead",
  "sensor_config": {"ppfd_sensors": 4},
  "notes": "Free-text notes"
}
```

All fields except `experiment_id`, `date_start`, `date_end` are optional.

## Timestamp Handling

Timestamps may be:
- **ISO-8601 strings** (`"2024-01-15T08:00:00"`) — converted via
  `datetime.fromisoformat()`, assumed UTC if timezone-naive.
- **Float seconds** since Unix epoch — used as-is.

The loader aligns all events to a **common epoch** (earliest event = t = 0)
so that all experiments share the same time axis.

## Adding a New Experiment

1. Create `data/raw/events/<your_exp_id>/events.csv`
2. Optionally add `metadata.json` in the same folder
3. Run `make data` to validate and regenerate splits

## Event Extractor (Continuous Sensors)

If you have continuous sensor time-series (PPFD, temperature, etc.) rather
than pre-labelled events, use `EventExtractor`:

```python
from learned_density.data.event_extractor import EventExtractor, ExtractionMethod
import numpy as np

extractor = EventExtractor(
    method=ExtractionMethod.ZSCORE,
    x_pos=3.5, y_pos=2.0,  # sensor location
    sensor_id="ppfd_row3",
)
events = extractor.extract(timestamps, ppfd_values, event_type="ppfd_anomaly")
```

Three methods: `zscore`, `quantile`, `changepoint` (requires `ruptures`).
