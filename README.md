# Assistant de cuisine intelligent

Application qui identifie les aliments présents sur une photographie avec un modèle de détection d'objets (YOLOE), puis propose trois recettes personnalisées avec un modèle de langage local (Ollama).

Aucun entraînement, aucune API payante et aucune base de données : tout fonctionne en local.

## Fonctionnalités

1. **Acquisition d'une image** : import d'une photo (JPG ou PNG), affichage de l'image originale, changement d'image à tout moment.
2. **Détection des aliments** : rectangles de détection, nom de l'aliment et score de confiance. La liste des aliments détectés est récupérée automatiquement.
3. **Gestion des ingrédients** : l'utilisateur peut ajouter un ingrédient non détecté, supprimer une détection incorrecte ou renommer un ingrédient.
4. **Génération de recettes** : trois recettes envoyées par un modèle de langage via Ollama, avec nom, ingrédients nécessaires, ingrédients manquants, temps de préparation et étapes.
5. **Personnalisation** : nombre de personnes, temps maximal, difficulté, type de repas et régime alimentaire, intégrés dynamiquement dans le prompt.
6. **Interface** : application web Streamlit regroupant toutes les fonctionnalités.

## Architecture

```
Photographie des aliments
        │
        ▼
      YOLOE ──► Liste des ingrédients
        │
        ▼
Validation et correction par l'utilisateur
        │
        ▼
  LLM (Ollama) ◄── Ingrédients + préférences + prompt
        │
        ▼
 Recettes personnalisées
```

## Organisation du projet

| Fichier | Rôle |
|---|---|
| `app.py` | Interface Streamlit : image, détections, correction, préférences, recettes |
| `detection.py` | Détection des aliments avec YOLOE (image annotée et liste des aliments) |
| `generation_recette.py` | Construction du prompt et appel au modèle de langage via Ollama |
| `requirements.txt` | Dépendances Python |

## Prérequis

- **Python 3.11 ou plus récent** (testé avec Python 3.14 sous Windows).
- **Git** : YOLOE installe la bibliothèque CLIP depuis GitHub.
- **[Ollama](https://ollama.com)**, installé et lancé.
- Environ 10 Go d'espace disque et 8 Go de RAM recommandés.

## Installation

Depuis le dossier du projet :

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

python -m pip install -r requirements.txt
ollama pull qwen3.5:4b
```

## Lancement

Avec l'environnement virtuel activé, depuis le dossier du projet :

```bash
python -m streamlit run app.py
```

La page s'ouvre dans le navigateur (`http://localhost:8501`).

**Premier lancement** : il télécharge les modèles YOLOE (`yoloe-26s-seg.pt`, environ 30 Mo) et l'encodeur de texte (`mobileclip2_b.ts`, environ 250 Mo) dans le dossier courant. Une connexion internet est nécessaire une seule fois et le démarrage est plus long.

## Utilisation

1. Importez une photo contenant des aliments.
2. Regardez les détections (rectangles, noms et scores). Le curseur règle le score de confiance minimal.
3. Corrigez la liste des ingrédients dans le tableau : modifiez une case, ajoutez une ligne en bas, ou supprimez une ligne.
4. Choisissez vos préférences (personnes, temps maximal, difficulté, type de repas, régime).
5. Cliquez sur **Générer 3 recettes**. Selon la machine, cela peut prendre plusieurs minutes.

Réglez le curseur de confiance avant de corriger la liste : le déplacer réinitialise la liste.

## Choix techniques

- **YOLOE-26 (Ultralytics)** : modèle préentraîné à vocabulaire ouvert. On lui fournit les noms des aliments à chercher (liste `ALIMENTS` dans `detection.py`, 23 aliments), alors que le YOLO standard entraîné sur COCO ne connaît qu'une dizaine d'aliments. Pour ajouter un aliment, ajoutez son nom anglais et sa traduction dans ce dictionnaire.
- **Ollama et `qwen3.5:4b`** : modèle de langage local, qui tient sur une machine de 8 Go de RAM. Le modèle se change avec la constante `MODELE` dans `generation_recette.py`.
- **Pydantic** : la réponse du modèle est imposée au format JSON, ce qui rend l'affichage fiable.
- **Streamlit** : interface web, avec un tableau éditable pour les ingrédients.

## Prompt

Le prompt (fonction `creer_prompt` dans `generation_recette.py`) contient :

- la liste des ingrédients validés par l'utilisateur ;
- les préférences (personnes, temps, difficulté, repas, régime), insérées dynamiquement ;
- des règles contre les inventions : trois recettes exactement, utilisation principale des ingrédients disponibles, tout autre ingrédient déclaré comme manquant (trois au maximum), étapes sans ingrédient absent de la recette.

Deux contraintes sont ajoutées dans le code : le format JSON est imposé par un schéma, et les ingrédients « utilisés » ne peuvent être que ceux de la liste validée (plus sel, poivre, huile et eau, toujours considérés comme disponibles). La température est fixée à 0,3.

## Limites connues

- Seuls les aliments de la liste `ALIMENTS` peuvent être détectés.
- Le modèle de détection confond des aliments de forme ou de couleur proches. Sur un test avec une planche de 16 aliments, seules 3 détections sur 10 étaient justes : la correction par l'utilisateur est indispensable.
- Le score de confiance ne garantit pas la justesse d'une détection.
- Le modèle de langage peut se tromper ou inventer des détails : l'application signale si le temps de préparation dépasse le maximum demandé, mais les recettes doivent être relues.
- La génération peut être lente sans carte graphique.

## Dépannage

- **`No module named 'clip'`** : installez Git, ouvrez un nouveau terminal, puis lancez `python -m pip install git+https://github.com/ultralytics/CLIP.git`.
- **Windows bloque `pip.exe` ou une bibliothèque** (stratégie de contrôle d'application) : utilisez `python -m pip` à la place de `pip`. Si le blocage concerne la bibliothèque `regex`, `python -m pip install --force-reinstall regex==2025.11.3` a fonctionné sur la machine de développement.
- **La génération échoue** : vérifiez qu'Ollama est lancé et que `ollama list` affiche `qwen3.5:4b`.
- **Le modèle YOLOE se retélécharge** : lancez toujours l'application depuis le dossier du projet.

## Avertissement

Les recettes générées doivent être vérifiées par l'utilisateur, notamment en matière d'allergies et de sécurité alimentaire.
