"""Interface"""
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from detection import detecter
from generation_recette import generer_recettes

st.set_page_config(page_title="Assistant de cuisine", page_icon="🍳")
st.title("🍳 Assistant de cuisine intelligent")

# 1. Acquisition de l'image
fichier = st.file_uploader("Importez une photo d'aliments", type=["jpg", "jpeg", "png"])
confiance = st.slider("Score de confiance minimal", 0.05, 0.90, 0.25, 0.05)

if fichier is None:
    st.info("Importez une photo pour commencer.")
    st.stop()

# Remet les photos dans le bon sens
image = ImageOps.exif_transpose(Image.open(fichier)).convert("RGB")

# 2. Détection
image_annotee, detections = detecter(image, confiance)

colonne1, colonne2 = st.columns(2)
colonne1.image(image, caption="Image originale")
colonne2.image(image_annotee, caption="Détections")

# 3. Gestion
st.subheader("Vos ingrédients")
st.caption("Modifiez une case, ajoutez une ligne en bas, ou cochez une ligne puis supprimez-la.")

noms = sorted({d["nom"] for d in detections})  # sans doublons
tableau = st.data_editor(
    pd.DataFrame({"Ingrédient": pd.Series(noms, dtype="str")}),
    num_rows="dynamic",
    hide_index=True,
    key=f"ingredients_{fichier.file_id}_{confiance}",
)

ingredients = [str(n).strip() for n in tableau["Ingrédient"].dropna() if str(n).strip()]
st.write("**Liste validée :**", ", ".join(ingredients) or "aucun ingrédient")

# 4. Préférences
st.subheader("Vos préférences")
c1, c2 = st.columns(2)
preferences = {
    "personnes": c1.number_input("Nombre de personnes", 1, 12, 2),
    "temps_max": c2.slider("Temps maximal (minutes)", 10, 120, 30, 5),
    "difficulte": c1.selectbox("Difficulté", ["facile", "moyenne", "difficile"]),
    "repas": c2.selectbox(
        "Type de repas", ["petit-déjeuner", "déjeuner", "dîner", "dessert"], index=1
    ),
    "regime": st.selectbox(
        "Régime alimentaire",
        ["aucun", "végétarien", "végétalien", "sans gluten", "sans lactose"],
    ),
}

# 5. Génération des recettes
if st.button("Générer 3 recettes", type="primary", disabled=not ingredients):
    st.session_state.pop("recettes", None)
    try:
        with st.spinner("Génération en cours (cela peut prendre plusieurs minutes)..."):
            resultat = generer_recettes(ingredients, preferences)
        st.session_state["recettes"] = (fichier.file_id, resultat)
    except Exception as erreur:
        st.error(f"La génération a échoué : {erreur}")

file_id, recettes = st.session_state.get("recettes", (None, []))
if file_id == fichier.file_id:
    st.warning("Vérifiez les recettes : allergies, régime et sécurité alimentaire.")
    for recette in recettes:
        st.subheader(recette["nom"])
        st.write(f"⏱️ {recette['temps_minutes']} minutes")
        if recette["temps_minutes"] > preferences["temps_max"]:
            st.error("Cette recette dépasse le temps maximal demandé.")

        manquants = recette["ingredients_manquants"]
        st.markdown("**Ingrédients nécessaires**")
        for i in recette["ingredients_disponibles"] + manquants:
            st.write(f"- {i['nom']} : {i['quantite']}")
        st.write(
            "**Ingrédients manquants :**",
            ", ".join(i["nom"] for i in manquants) or "aucun",
        )

        st.markdown("**Préparation**")
        for numero, etape in enumerate(recette["etapes"], 1):
            st.write(f"{numero}. {etape}")