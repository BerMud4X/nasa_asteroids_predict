# Hazardous asteroid classifier (NASA NeoWs)

![MOID vs H](moid_vs_h.png)

Can we predict NASA's "potentially hazardous asteroid" (PHA) flag, and how much of it is just a two-number rule?

## Run

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
$env:NASA_API_KEY = "<your key>"   # never written to any file
python build_data.py               # ~5 min first run, cached afterwards
python models.py                   # prints metrics, writes plots + results.txt
```

## How it works

NASA flags an asteroid as "potentially hazardous" when it can pass within 0.05 au of Earth's orbit
and is bigger than roughly H = 22. I download ~6,000 asteroids, then ask two questions. First, does a tiny
tree on just those two numbers recover the flag (it should, since it is the definition)? Second, can a
random forest guess the flag *without* those numbers, using only how the orbit is shaped and how close
and fast the asteroid passed? The gap between the two shows how much information the flag really needs.

## Data

`build_data.py` pages through `/neo/rest/v1/neo/browse` (`size=20`, pages 0-299, ~6,000 asteroids).
Each page is cached in `asteroids/page_N.json`, so reruns make no API calls. Requests sleep 1 s,
retry with backoff, and send the key in an `X-Api-Key` header (so it can't leak into logged URLs).

`asteroids.csv` has one row per asteroid: id, name, `absolute_magnitude_h`, diameter min/max (km),
`miss_distance_au_min` (closest approach in the record), `velocity_km_s_max` (fastest approach),
the orbital elements (MOID, eccentricity, inclination, semi-major axis, perihelion, aphelion, period),
and the label `hazardous`. Rows with missing model features are dropped before modelling.

The flag is imbalanced: hazardous asteroids are a small minority (exact balance is printed first by `models.py`).

## Models

Both use the same stratified 80/20 split (`random_state=42`); metrics are on the 20 % test set, hazardous class.

- **Model A - random forest** (300 trees, `class_weight="balanced"`). Only close-approach and orbit-shape
  features: miss distance, velocity, eccentricity, inclination, semi-major axis, perihelion, aphelion, period.
  MOID, H and diameter are excluded, because they *define* the label, so this tests whether the flag is
  recoverable from the orbit's shape alone.
- **Model B - decision tree**, `max_depth=2`, only MOID and H. A rule check: NASA defines a PHA as
  MOID <= 0.05 au **and** H <= 22, so a depth-2 tree should rediscover those two thresholds.

## Results

6,000 asteroids downloaded; 5,676 had every feature and were used. Hazardous: 1,107 (19.5 %), not hazardous: 4,569 (80.5 %).
Test set: 1,136 asteroids (222 hazardous). Full output in [results.txt](results.txt).

| Model | Features | Precision | Recall | TN / FP / FN / TP |
|---|---|---|---|---|
| A - random forest | orbit shape + close approach | 0.477 | 0.572 | 775 / 139 / 95 / 127 |
| B - decision tree, depth 2 | MOID + H | 1.000 | 0.968 | 914 / 0 / 7 / 215 |

Model B's splits: MOID <= 0.05 au, then H <= 22.05. It rediscovers NASA's rule almost exactly.
It finds 215 of 222 hazardous asteroids in the test set with no false alarms.

Model A, without MOID, H or diameter, finds 127 of 222 (57 %) but only 48 % of its alarms are real.
Top features: perihelion distance (0.23), closest miss distance (0.19), velocity (0.14); the other five are 0.08-0.10 each.
Orbit shape carries signal (MOID is geometric), but size (H) is invisible to it, so it cannot get close to the rule.

![Model A feature importance](feature_importance.png)
