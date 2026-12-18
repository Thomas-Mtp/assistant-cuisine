"""Génération de recettes avec un modèle local via Ollama."""
import json
import re
import time
import unicodedata
from typing import Literal

from ollama import chat
from pydantic import BaseModel, Field, ValidationError, create_model

MODELE = "qwen3.5:4b"
BASIQUES = ["sel", "poivre", "huile", "eau"]

# Mots incompatibles avec chaque régime (sans accents, au singulier).
VIANDES_POISSONS = {
    "viande", "porc", "boeuf", "veau", "agneau", "mouton", "poulet", "poule",
    "dinde", "canard", "volaille", "lapin", "jambon", "saucisse", "saucisson",
    "lardon", "lard", "bacon", "steak", "bavette", "escalope",
    "entrecote", "gigot", "foie", "boudin", "chorizo", "merguez",
    "charcuterie", "poisson", "saumon", "thon", "cabillaud", "colin",
    "dorade", "truite", "morue", "hareng", "maquereau", "sardine", "anchois",
    "crevette", "crabe", "homard", "langoustine", "huitre", "calmar",
    "poulpe",
}
LAITAGES = {
    "lait", "creme", "yaourt", "yogourt", "beurre", "beurrer", "beurrez", "fromage", "mozzarella",
    "parmesan", "emmental", "gruyere", "camembert", "brie", "chevre", "feta",
    "ricotta", "mascarpone", "roquefort", "comte", "cheddar", "raclette",
    "reblochon", "burrata", "kefir", "faisselle", "chantilly",
}
GLUTEN = {
    "pain", "pate", "farine", "ble", "semoule", "couscous", "boulgour",
    "bulgur", "orge", "seigle", "epeautre", "avoine", "biscuit", "gateau",
    "brioche", "baguette", "croissant", "pizza", "nouille", "spaghetti",
    "tagliatelle", "macaroni", "penne", "lasagne", "ravioli", "chapelure",
    "panure", "seitan", "biere",
}
INTERDITS = {
    "végétarien": VIANDES_POISSONS,
    "végétalien": VIANDES_POISSONS | LAITAGES | {"oeuf", "miel", "mayonnaise", "omelette"},
    "sans lactose": LAITAGES,
    "sans gluten": GLUTEN,
}
# « lait de coco », « beurre de cacahuète »... : un laitage végétal reste autorisé.
# Les mots ambigus (« rôti » = rôti au four, « moule » = moule à gâteau) ne sont pas
# dans les listes ci-dessus, pour ne pas signaler à tort une recette conforme.
VEGETAL = {
    "coco", "soja", "avoine", "amande", "noisette", "cajou", "riz", "vegetal",
    "cacahuete", "arachide",
}


def _formes(mot):
    """Un mot et son singulier supposé."""
    return {mot, mot[:-1]} if len(mot) > 3 and mot[-1] in "sx" else {mot}


def mots_interdits(texte, regime):
    """Mots de `texte` incompatibles avec le régime (liste vide si tout va bien)."""
    interdits = INTERDITS.get(regime, set())
    texte = unicodedata.normalize("NFD", texte.lower().replace("œ", "oe"))
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")
    mots = re.findall(r"[a-z]+", texte)
    vegetal = any(_formes(mot) & VEGETAL for mot in mots)
    trouves = set()
    for mot in mots:
        for forme in _formes(mot) & interdits:
            if not (vegetal and forme in LAITAGES):
                trouves.add(forme)
    return sorted(trouves)


def filtrer_ingredients(ingredients, regime):
    """Sépare les ingrédients compatibles avec le régime de ceux à exclure."""
    gardes = [i for i in ingredients if not mots_interdits(i, regime)]
    exclus = [i for i in ingredients if mots_interdits(i, regime)]
    return gardes, exclus


def verifier_regime(recette, regime):
    """Mots incompatibles avec le régime dans une recette (nom, ingrédients, étapes)."""
    textes = [recette["nom"], *recette["etapes"]]
    textes += [i["nom"] for i in recette["ingredients_disponibles"]]
    textes += [i["nom"] for i in recette["ingredients_manquants"]]
    return mots_interdits(" ".join(textes), regime)


class Manquant(BaseModel):
    nom: str
    quantite: str


def creer_format(disponibles):
    """Structure attendue : le modèle ne peut « utiliser » que ce qui est disponible."""
    Utilise = create_model(
        "Utilise", nom=(Literal[tuple(disponibles)], ...), quantite=(str, ...)
    )
    Recette = create_model(
        "Recette",
        nom=(str, ...),
        ingredients_disponibles=(list[Utilise], Field(min_length=1)),
        ingredients_manquants=(list[Manquant], ...),
        temps_minutes=(int, ...),
        etapes=(list[str], Field(min_length=2)),
    )
    return create_model(
        "Recettes", recettes=(list[Recette], Field(min_length=3, max_length=3))
    )


def creer_prompt(ingredients, preferences, schema):
    return f"""Tu es un chef cuisinier. Propose exactement 3 recettes différentes, en français.

Ingrédients disponibles : {", ".join(ingredients)}
Toujours disponibles : {", ".join(BASIQUES)}

Préférences à respecter :
- Nombre de personnes : {preferences["personnes"]}
- Temps maximal (préparation et cuisson) : {preferences["temps_max"]} minutes
- Difficulté : {preferences["difficulte"]}
- Type de repas : {preferences["repas"]}
- Régime alimentaire : {preferences["regime"]}

Règles :
1. Chaque recette repose principalement sur les ingrédients disponibles.
2. Tu n'es pas obligé de tous les utiliser. Exclus ceux qui sont contraires au régime.
3. "ingredients_disponibles" ne contient que des ingrédients de la liste disponible ou des ingrédients toujours disponibles, et chacun doit servir dans au moins une étape.
4. "ingredients_manquants" ne contient que des ingrédients ABSENTS de ces deux listes et réellement utilisés dans les étapes, 3 maximum. N'y mets jamais un ingrédient de la liste disponible. Si rien ne manque, renvoie une liste vide [].
5. Les étapes ne mentionnent aucun ingrédient qui ne figure pas dans la recette.
6. Les recettes doivent être cohérentes et réalistes, comme de vrais plats que l'on cuisine habituellement.
7. Donne les quantités pour le nombre de personnes demandé.

Réponds uniquement en JSON selon ce schéma :
{json.dumps(schema, ensure_ascii=False)}
"""


def est_cite(nom, etapes):
    """Vrai si le nom d'un ingrédient apparaît dans les étapes (pluriel toléré)."""
    racine = nom.strip().lower()
    if len(racine) > 4:
        racine = racine[:-1]
    return any(racine in etape.lower() for etape in etapes)


def corriger_manquants(recettes, disponibles):
    """Corrige les ingrédients « manquants » :
    - ceux qui sont dans la liste disponible repassent parmi les disponibles ;
    - ceux qu'aucune étape ne cite sont supprimés."""
    connus = {nom.lower(): nom for nom in disponibles}
    for recette in recettes:
        deja = {i["nom"].lower() for i in recette["ingredients_disponibles"]}
        vrais_manquants = []
        for m in recette["ingredients_manquants"]:
            cle = m["nom"].strip().lower()
            if cle in connus:
                if cle not in deja:
                    recette["ingredients_disponibles"].append(
                        {"nom": connus[cle], "quantite": m["quantite"]}
                    )
                    deja.add(cle)
            elif est_cite(m["nom"], recette["etapes"]):
                vrais_manquants.append(m)
        recette["ingredients_manquants"] = vrais_manquants
    return recettes


def generer_recettes(ingredients, preferences):
    # Les ingrédients contraires au régime ne sont même pas envoyés au modèle.
    ingredients, _ = filtrer_ingredients(ingredients, preferences["regime"])
    if not ingredients:
        raise ValueError("Aucun ingrédient de la liste n'est compatible avec le régime.")

    disponibles = list(dict.fromkeys(ingredients + BASIQUES))
    Format = creer_format(disponibles)
    schema = Format.model_json_schema()
    prompt = creer_prompt(ingredients, preferences, schema)
    debut = time.perf_counter()

    # 1er essai sans réflexion (rapide). Certaines versions d'Ollama ignorent alors
    # le format demandé : le 2e essai laisse le modèle réfléchir.
    for reglage in ({"think": False}, {}):
        reponse = chat(
            model=MODELE,
            messages=[{"role": "user", "content": prompt}],
            format=schema,
            options={"temperature": 0.3, "num_ctx": 8192},
            **reglage,
        )
        texte = reponse.message.content
        try:
            json_seul = texte[texte.find("{") : texte.rfind("}") + 1]
            recettes = Format.model_validate_json(json_seul).model_dump()["recettes"]
            print(f"Génération terminée en {time.perf_counter() - debut:.0f} s")
            return corriger_manquants(recettes, disponibles)
        except ValidationError as erreur:
            derniere_erreur = erreur

    raise RuntimeError(f"Réponse du modèle invalide : {derniere_erreur}")
