"""Download NeoWs browse pages (cached) and build asteroids.csv."""
import json, os, sys, time
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.nasa.gov/neo/rest/v1/neo/browse"
CACHE = Path("asteroids")
PAGES = range(300)


def fetch_page(session, page, key):
    f = CACHE / f"page_{page}.json"
    if f.exists():
        return json.loads(f.read_text())
    for attempt in range(6):
        try:
            # key goes in a header so it never shows up in URLs / error messages
            r = session.get(URL, params={"page": page, "size": 20},
                            headers={"X-Api-Key": key}, timeout=30)
            if r.status_code == 429:
                time.sleep(60)
                continue
            r.raise_for_status()
            f.write_text(r.text)
            time.sleep(1)
            return r.json()
        except requests.RequestException as e:
            print(f"page {page} attempt {attempt + 1} failed: {type(e).__name__}", file=sys.stderr)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"page {page} failed after retries")


def row(a):
    km = a["estimated_diameter"]["kilometers"]
    cad = a.get("close_approach_data") or []
    o = a.get("orbital_data") or {}
    return {
        "id": a["id"], "name": a["name"],
        "absolute_magnitude_h": a.get("absolute_magnitude_h"),
        "diameter_km_min": km["estimated_diameter_min"],
        "diameter_km_max": km["estimated_diameter_max"],
        "miss_distance_au_min": min((float(c["miss_distance"]["astronomical"]) for c in cad), default=None),
        "velocity_km_s_max": max((float(c["relative_velocity"]["kilometers_per_second"]) for c in cad), default=None),
        **{k: o.get(k) for k in ["minimum_orbit_intersection", "eccentricity", "inclination",
                                 "semi_major_axis", "perihelion_distance", "aphelion_distance",
                                 "orbital_period"]},
        "hazardous": a["is_potentially_hazardous_asteroid"],
    }


if __name__ == "__main__":
    key = os.environ.get("NASA_API_KEY")
    CACHE.mkdir(exist_ok=True)
    rows = []
    with requests.Session() as s:
        for p in PAGES:
            if not key and not (CACHE / f"page_{p}.json").exists():
                sys.exit("NASA_API_KEY is not set and the cache is incomplete.")
            rows += [row(a) for a in fetch_page(s, p, key)["near_earth_objects"]]
    df = pd.DataFrame(rows).drop_duplicates("id")
    num = df.columns.difference(["id", "name", "hazardous"])
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df.to_csv("asteroids.csv", index=False)
    print(f"{len(df)} asteroids -> asteroids.csv")
