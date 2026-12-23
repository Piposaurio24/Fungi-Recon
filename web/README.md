---
title: Chile Fungi ID
emoji: 🍄
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Name 57 Chilean fungi from a photo, on your device
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Chile Fungi ID · Hongos de Chile ID

Upload a photo of a fungus seen in Chile and get the species, its name in Chile, where and when it
grows, and any sourced toxicity warning. In Spanish or English.

Sube una foto de un hongo visto en Chile y obtén la especie, su nombre, dónde y cuándo crece, y
las advertencias de toxicidad con su fuente. En español o inglés.

**Never eat a mushroom identified with this app.** It never says a species is edible. It always shows
that notice, and it warns loudly whenever a deadly species (Amanita toxica, A. phalloides, Gyromitra
antarctica, the false morel) is among its 3 most likely guesses. Toxicity warnings cite Waldo Lazo, *Hongos de Chile:
Atlas micológico* (2016), by page. Sentences about eating are removed from the Wikipedia summaries.

**Everything runs in your browser** (onnxruntime-web): the photo never leaves your device. The model
downloads once (173 MB, 16-bit weights; 8-bit ones changed 0.7% of answers, too many for this app)
and is then kept by the browser.

BioCLIP (ViT-B/16), fine-tuned end to end on Creative Commons photos from iNaturalist, names one of 57
common Chilean fungi from the whole photo, including true morels (Morchella, as one genus-level class). An optional region + month prior breaks ties. Test set: 95.9%
top-1 (96.5% with region and month), 99.2% top-5; probabilities are temperature-calibrated, and a
"Not sure" warning appears below 70%.
