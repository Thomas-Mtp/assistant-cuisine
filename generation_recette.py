"""génération"""
import json
from typing import Literal

from ollama import chat
from pydantic import BaseModel, Field, ValidationError, create_model

MODELE = "qwen3.5:4b"
BASIQUES = ["sel", "poivre", "huile", "eau"]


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
    return f"""Tu es un chef cuisinier. Propose exactement 3 recettes différentes.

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
3. Tout autre ingrédient va dans "ingredients_manquants" (3 maximum par recette).
4. Les étapes ne mentionnent aucun ingrédient absent de la recette.
5. Donne les quantités pour le nombre de personnes demandé.

Réponds uniquement en JSON selon ce schéma :
{json.dumps(schema, ensure_ascii=False)}
"""


def generer_recettes(ingredients, preferences):
    disponibles = list(dict.fromkeys(ingredients + BASIQUES))
    Format = creer_format(disponibles)
    schema = Format.model_json_schema()
    prompt = creer_prompt(ingredients, preferences, schema)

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
            return Format.model_validate_json(json_seul).model_dump()["recettes"]
        except ValidationError as erreur:
            derniere_erreur = erreur

    raise RuntimeError(f"Réponse du modèle invalide : {derniere_erreur}")