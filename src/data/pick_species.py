"""Pick the most-observed fungi species in Chile from iNaturalist.

Uses research-grade observation counts as a proxy for "common and well photographed",
which is exactly what a classifier needs: lots of labelled images. Fungi are far less
observed than birds (only ~56 Chilean species reach 100 research-grade observations,
against 75 birds above 200), so the default cutoff is 100.

Safety species are added whatever their count: deadly mushrooms that grow in Chile but are
rarely photographed there. Without them the model would name a look-alike instead. Their
training photos are topped up from anywhere in the world (download_photos.py).

Genus classes are added whatever their count: groups whose species are hard to tell apart even
for experts, so most observations stop at the genus. True morels (Morchella) are one: no species
reaches the cutoff, but together they are common, and without a class the model named morels as
shaggy manes. They are trained on all Chilean observations, including unverified ones (all_grades:
see download_photos.py); validation and test use research-grade ones only.

It also records each species' count in Argentina: the southern beech (Nothofagus) forests
continue across the Andes, and Argentine photos can add training data (never test data).

Usage:
    python src/data/pick_species.py --min-obs 100
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://api.inaturalist.org/v1"
FUNGI_TAXON_ID = 47170
# Deadly in Chile (Lazo 2016, Hongos de Chile, pp. 277, 285) but with only ~20 research-grade Chilean observations.
SAFETY_SPECIES = ["Amanita phalloides"]
GENUS_CLASSES = {"Morchella": ("Morchelas", "true morels")}  # name: (Spanish, English) fallback names
LICHENS_CLASS_ID = 54743  # Lecanoromycetes: most lichens. Left out: one lichen class would attract every lichen photo.
HEADERS = {"User-Agent": "chile-fungi-id/0.1 (portfolio project)"}
OUT = Path(__file__).resolve().parents[2] / "data" / "processed" / "species.csv"


def get(path: str, **params) -> dict:
    resp = requests.get(f"{API}{path}", params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    time.sleep(1)  # iNaturalist asks for at most ~1 request per second
    return resp.json()


def find_country_place_id(name: str) -> int:
    results = get("/places/autocomplete", q=name)["results"]
    for place in results:
        if place.get("name") == name and place.get("admin_level") == 0:
            return place["id"]
    raise RuntimeError(f"Could not find the country {name!r} among: {[p.get('display_name') for p in results]}")


def species_counts(place_id: int, locale: str, preferred_place_id: int | None = None) -> list[dict]:
    """All research-grade fungi species counts for a place (paged; Chile has ~800 species)."""
    results: list[dict] = []
    page = 1
    while True:
        data = get(
            "/observations/species_counts",
            place_id=place_id,
            taxon_id=FUNGI_TAXON_ID,
            quality_grade="research",
            rank="species",
            per_page=500,
            page=page,
            locale=locale,
            # Chilean common names, e.g. "Digüeñe". Only for Spanish: a preferred place
            # overrides the locale, so English would come back in Spanish too.
            **({"preferred_place_id": preferred_place_id} if preferred_place_id else {}),
        )
        results += data["results"]
        if len(results) >= data["total_results"] or not data["results"]:
            return results
        page += 1


def genus_rows(chile: int, argentina: int) -> list[dict]:
    """One species.csv row per GENUS_CLASSES entry, with research-grade counts in Chile and Argentina."""
    rows = []
    for name, (es, en) in GENUS_CLASSES.items():
        taxon = next(t for t in get("/taxa", q=name, rank="genus")["results"] if t["name"] == name)
        count = lambda place: get("/observations", taxon_id=taxon["id"], place_id=place,  # noqa: E731
                                  quality_grade="research", per_page=0)["total_results"]
        rows.append({"taxon_id": taxon["id"], "scientific_name": name, "name_es": es, "name_en": en,
                     "observations": count(chile), "observations_argentina": count(argentina),
                     "worldwide_topup": False, "all_grades": True})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top", type=int, default=100, help="keep at most this many species")
    parser.add_argument("--min-obs", type=int, default=100, help="drop species with fewer research-grade observations in Chile")
    args = parser.parse_args()

    chile = find_country_place_id("Chile")
    argentina = find_country_place_id("Argentina")
    print(f"Chile place_id = {chile}, Argentina place_id = {argentina}")

    es = species_counts(chile, "es", preferred_place_id=chile)
    en_names = {r["taxon"]["id"]: r["taxon"].get("preferred_common_name") for r in species_counts(chile, "en")}
    ar_counts = {r["taxon"]["id"]: r["count"] for r in species_counts(argentina, "es")}

    rows = [
        {
            "taxon_id": r["taxon"]["id"],
            "scientific_name": r["taxon"]["name"],
            "name_es": r["taxon"].get("preferred_common_name"),
            "name_en": en_names.get(r["taxon"]["id"]),
            "observations": r["count"],
            "observations_argentina": ar_counts.get(r["taxon"]["id"], 0),
            "ancestor_ids": "/".join(map(str, r["taxon"].get("ancestor_ids", []))),
        }
        for r in es
    ]
    df = pd.DataFrame(rows).sort_values("observations", ascending=False)
    lichen = df["ancestor_ids"].str.split("/").map(lambda ids: str(LICHENS_CLASS_ID) in ids)
    if lichen.any():
        print(f"Leaving out {lichen.sum()} lichen species")
    df = df[~lichen]
    df = df[df["observations"] >= args.min_obs].head(args.top)
    df["worldwide_topup"] = False
    missing = [n for n in SAFETY_SPECIES if n not in set(df["scientific_name"])]
    safety = pd.DataFrame([r for r in rows if r["scientific_name"] in missing]).assign(worldwide_topup=True)
    if len(safety) < len(missing):
        print(f"WARNING: no research-grade Chilean observations for some safety species: {missing}")
    df = pd.concat([df, safety], ignore_index=True)
    df["all_grades"] = False
    df = pd.concat([df, pd.DataFrame(genus_rows(chile, argentina))], ignore_index=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["ancestor_ids"]).to_csv(OUT, index=False, encoding="utf-8")
    print(f"Kept {len(df)} species (min {args.min_obs} obs in Chile) -> {OUT}")
    print(df.drop(columns=["ancestor_ids"]).to_string(index=False))


if __name__ == "__main__":
    main()
