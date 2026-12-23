"""Interface text in Spanish and English. Every key must exist in both (tests check this).

Safety wording: the app never says a mushroom is edible or safe. Warnings come only from a cited
source (data/processed/species_info.csv: toxicity, lookalike_*), and an empty value is shown as
"no specific warning in our source", never as "safe".
"""

from __future__ import annotations

LANGUAGES = [("Español", "es"), ("English", "en")]
UNKNOWN = "?"  # dropdown value for "don't know" (region or month)

# Approximate latitude of each region's capital: enough for 3-degree latitude bands.
REGIONS = {
    "Arica y Parinacota": -18.5,
    "Tarapacá": -20.2,
    "Antofagasta": -23.6,
    "Atacama": -27.4,
    "Coquimbo": -29.9,
    "Valparaíso": -33.0,
    "Metropolitana": -33.45,
    "O'Higgins": -34.2,
    "Maule": -35.4,
    "Ñuble": -36.6,
    "Biobío": -36.8,
    "La Araucanía": -38.7,
    "Los Ríos": -39.8,
    "Los Lagos": -41.5,
    "Aysén": -45.6,
    "Magallanes": -53.2,
}

TEXT = {
    "es": {
        "title": "Hongos de Chile ID",
        "intro": "Sube una foto de un hongo visto en Chile. El modelo reconoce la especie entre {n} hongos "
                 "comunes de Chile. Precisión en prueba: **{top1}** acierta a la primera, **{top5}** entre las "
                 "5 primeras, en {photos} fotos que nunca vio. Modelo: {model}.",
        "never_eat": "**Nunca comas un hongo identificado con esta app.** Una foto no basta para saber si un "
                     "hongo es venenoso: hay especies mortales muy parecidas a otras inofensivas, y el modelo "
                     "también se equivoca. Esta app no dice si un hongo es comestible.",
        "photo": "Foto del hongo",
        "region": "Región (opcional)",
        "month": "Mes (opcional)",
        "unknown": "No sé",
        "top5": "5 más probables",
        "ref_photo": "Cómo es",
        "footer": "<sub>Fotos: colaboradores de iNaturalist, licencias Creative Commons, con crédito en cada "
                  "resultado. Textos: Wikipedia (CC BY-SA), sin las frases sobre si se come. Advertencias de "
                  "toxicidad: Waldo Lazo, *Hongos de Chile: Atlas micológico* (2.ª ed., 2016), con su página. "
                  "La región y el mes acercan la respuesta a los hongos que de verdad aparecen ahí en esa época. "
                  "Si tu foto trae GPS y fecha, se usan solos.</sub>",
        "start": "Sube una foto de un hongo para empezar.",
        "confidence": "{p} de confianza",
        "endemic": "**Endémico de Chile**",
        "native": "Nativo de Chile",
        "introduced": "Introducido en Chile",
        "iucn": "UICN: {s}",
        "chile_status": "En Chile: {s}",
        "mapuche": "Mapudungun: {s}",
        "substrate": "Crece en: {s}",
        "fruiting": "Fructifica en Chile: {s}",
        "from_wikipedia": "De Wikipedia.",
        "other_language": "Resumen disponible solo en inglés (Wikipedia).",
        "inat": "Más en iNaturalist",
        "not_sure": "**No está seguro.** Las primeras opciones están cerca: revisa la lista. Si el hongo no es "
                    "una de las {n} especies que conoce el modelo, igual elegirá una de ellas.",
        "danger": "**Posible especie mortal.** Entre las 3 opciones más probables hay una especie mortal: "
                  "{names}. Trata este hongo como mortal: no lo comas ni lo des a nadie.",
        "danger_eaten": "Si alguien lo comió, llama de inmediato a CITUC (Centro de Información Toxicológica UC), "
                        "+56 2 2635 3800, o al 131 (SAMU), aunque todavía no tenga síntomas: los síntomas de las "
                        "especies mortales pueden tardar horas.",
        "tox_deadly": "☠ Mortal",
        "tox_toxic": "⚠ Tóxico",
        "tox_mild": "⚠ Ha causado malestar estomacal",
        "tox_suspect": "⚠ Sospechoso: la fuente advierte sobre todo su género",
        "tox_none": "La fuente no trae una advertencia específica para esta especie. Eso no significa que sea "
                    "segura.",
        "lookalike": "⚠ Se confunde con especies mortales",
        "source": "Fuente: {s}",
        "used": "Usó {what} para ajustar la respuesta.",
        "and": " y ",
        "photo_only": "Solo la foto (sin región ni mes).",
        "u_region": "la región", "u_gps": "el GPS de la foto", "u_month": "el mes", "u_date": "la fecha de la foto",
        "ref_credit": "Foto de referencia: {s}",
        "months": ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto",
                   "Septiembre", "Octubre", "Noviembre", "Diciembre"],
        "status": {"LC": "Preocupación menor", "NT": "Casi amenazada", "VU": "Vulnerable", "EN": "En peligro",
                   "CR": "En peligro crítico", "DD": "Datos insuficientes"},
    },
    "en": {
        "title": "Chile Fungi ID",
        "intro": "Upload a photo of a mushroom or other fungus seen in Chile. The model names the species out of "
                 "{n} common Chilean fungi. Test accuracy: **{top1}** top-1, **{top5}** top-5 on {photos} photos "
                 "it never saw. Model: {model}.",
        "never_eat": "**Never eat a mushroom identified with this app.** A photo is not enough to tell whether "
                     "a mushroom is poisonous: some deadly species look very much like harmless ones, and the "
                     "model makes mistakes too. This app does not say whether a mushroom is edible.",
        "photo": "Fungus photo",
        "region": "Region (optional)",
        "month": "Month (optional)",
        "unknown": "Don't know",
        "top5": "Top 5",
        "ref_photo": "What it looks like",
        "footer": "<sub>Photos: iNaturalist contributors, Creative Commons licenses, credited per result. Text: "
                  "Wikipedia (CC BY-SA), without sentences about eating. Toxicity warnings: Waldo Lazo, *Hongos "
                  "de Chile: Atlas micológico* (2nd ed., 2016), with page numbers. Region and month nudge the "
                  "guess toward fungi that actually appear there at that time of year. If your photo has GPS and "
                  "date data, they are used automatically.</sub>",
        "start": "Upload a photo of a fungus to start.",
        "confidence": "{p} confidence",
        "endemic": "**Endemic to Chile**",
        "native": "Native in Chile",
        "introduced": "Introduced in Chile",
        "iucn": "IUCN: {s}",
        "chile_status": "Chile: {s}",
        "mapuche": "Mapudungun: {s}",
        "substrate": "Grows on: {s}",
        "fruiting": "Fruits in Chile: {s}",
        "from_wikipedia": "From Wikipedia.",
        "other_language": "Summary only available in Spanish (Wikipedia).",
        "inat": "More on iNaturalist",
        "not_sure": "**Not sure.** The top guesses are close: check the list. If the fungus isn't one of the "
                    "{n} species this model knows, it will still guess one of them.",
        "danger": "**Possibly a deadly species.** One of the 3 most likely species is deadly: {names}. Treat "
                  "this mushroom as deadly: do not eat it or give it to anyone.",
        "danger_eaten": "If someone has eaten it, call CITUC (the Chilean poison centre, UC) at +56 2 2635 3800 "
                        "or 131 (SAMU) right away, even without symptoms: symptoms of the deadly species can take "
                        "hours to appear.",
        "tox_deadly": "☠ Deadly",
        "tox_toxic": "⚠ Toxic",
        "tox_mild": "⚠ Has caused stomach upsets",
        "tox_suspect": "⚠ Suspect: the source warns about its whole genus",
        "tox_none": "Our source has no specific warning for this species. That does not mean it is safe.",
        "lookalike": "⚠ Mistaken for deadly species",
        "source": "Source: {s}",
        "used": "Used {what} to adjust the guess.",
        "and": " and ",
        "photo_only": "Photo only (no region or month).",
        "u_region": "region", "u_gps": "photo GPS", "u_month": "month", "u_date": "photo date",
        "ref_credit": "Reference photo: {s}",
        "months": ["January", "February", "March", "April", "May", "June", "July", "August",
                   "September", "October", "November", "December"],
        "status": {"LC": "Least Concern", "NT": "Near Threatened", "VU": "Vulnerable", "EN": "Endangered",
                   "CR": "Critically Endangered", "DD": "Data Deficient"},
    },
}


def pick_language(accept_language: str | None) -> str:
    """Spanish for browsers that prefer it, else English. 'es-CL,es;q=0.9,en;q=0.8' -> 'es'."""
    for part in (accept_language or "").split(","):
        code = part.split(";")[0].strip().lower()[:2]
        if code in TEXT:
            return code
    return "en"
