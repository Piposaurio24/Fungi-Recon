"""Copy the app's data into web/data/ as JSON for the browser app.

    meta.json      model settings (temperature, prior weight, test scores) and the class order
    prior.json     the place + season prior (same file as app/prior.json)
    species.json   per species: names, status, facts, links, reference photo and song with credits
    text.json      the interface text in Spanish and English and the regions (both app/i18n.py)

The app never says a mushroom is edible, so every sentence of the Wikipedia summaries that
talks about eating, edibility or taste is dropped here (strip_edibility), and the export fails if
any such word is left in the text the app shows.

Usage: python src/web/export_data.py   (after src/export_app.py has filled app/)
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT  # noqa: E402

APP, OUT = ROOT / "app", ROOT / "web" / "data"
FIELDS = ["scientific_name", "name_es", "name_en", "establishment_chile", "iucn_status", "chile_status",
          "summary_es", "summary_en", "fact_es", "fact_en", "name_mapuche", "photo_url", "photo_attribution",
          "inat_url", "substrate_es", "substrate_en", "fruiting_months",
          "toxicity", "toxicity_source", "lookalike_es", "lookalike_en", "lookalike_source"]
# Words about eating, in Spanish and English. Broad on purpose: losing a harmless sentence
# ("consumes dead wood") costs little, showing "edible" next to a guess could cost a life.
EDIBILITY = re.compile(r"(?i)comest|edib|eatab|\beat|\bcom(e|en|er|ido)\b|gastronom|culinar|cocin|cook|"
                       r"delicac|delicio|sabor|taste|tasty|flavou?r|consum|recipe|receta|apreciad|prized|"
                       r"poison|venen|t[oó]xic")
SHOWN = ["summary_es", "summary_en", "fact_es", "fact_en"]


def strip_edibility(text: str) -> str:
    """Drop every sentence that talks about eating, taste or toxicity (toxicity has its own, sourced, field)."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(x for x in sentences if not EDIBILITY.search(x)).strip()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(APP / "model.pt", map_location="cpu", weights_only=False)
    meta = json.loads((APP / "model_meta.json").read_text(encoding="utf-8"))
    meta["classes"] = ckpt["classes"]
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    shutil.copy(APP / "prior.json", OUT / "prior.json")
    info = pd.read_csv(APP / "species_info.csv", keep_default_na=False).set_index("taxon_id")
    species = {str(t): {f: info.loc[t, f] for f in FIELDS} for t in ckpt["classes"]}
    for s in species.values():
        for f in SHOWN:
            s[f] = strip_edibility(s[f])
            if EDIBILITY.search(s[f]):
                sys.exit(f"{s['scientific_name']} {f} still talks about eating: {s[f]!r}")
    (OUT / "species.json").write_text(json.dumps(species, ensure_ascii=False), encoding="utf-8")
    sys.path.insert(0, str(APP))
    from i18n import REGIONS, TEXT  # noqa: PLC0415

    (OUT / "text.json").write_text(json.dumps({"text": TEXT, "regions": REGIONS}, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(f"wrote {', '.join(f.name for f in sorted(OUT.iterdir()))} to {OUT}")


if __name__ == "__main__":
    main()
