import sys
from PIL import Image
from ultralytics import YOLOE

# Nom anglais (compris par le modèle) -> nom français (affiché à l'utilisateur)
ALIMENTS = {
    "tomato": "tomate",
    "egg": "œuf",
    "potato": "pomme de terre",
    "onion": "oignon",
    "garlic": "ail",
    "carrot": "carotte",
    "bell pepper": "poivron",
    "zucchini": "courgette",
    "cucumber": "concombre",
    "lettuce": "salade",
    "broccoli": "brocoli",
    "mushroom": "champignon",
    "apple": "pomme",
    "banana": "banane",
    "orange": "orange",
    "lemon": "citron",
    "strawberry": "fraise",
    "cheese": "fromage",
    "milk carton": "lait",
    "bread": "pain",
    "meat": "viande",
    "chicken": "poulet",
    "fish": "poisson",
    "walnut": "noix",
    "parsley": "persil",
    "yogurt": "yaourt",
    "pumpkin": "potiron",
    "ham": "jambon",
    "sausage": "saucisse",
    "pork chop": "côte de porc",
    "butter": "beurre",
    "pasta": "pâtes",
    "rice": "riz",
    "pear": "poire",
    "grapes": "raisin",
    "cabbage": "chou",
    "eggplant": "aubergine",
    "avocado": "avocat",
    "corn": "maïs",
    "shrimp": "crevette",
}

modele = YOLOE("yoloe-26s-seg.pt")
modele.set_classes(list(ALIMENTS))


def detecter(image, confiance=0.25):

    resultat = modele.predict(image, conf=confiance, verbose=False)[0]
    # Affiche les noms français sur les rectangles
    resultat.names = dict(enumerate(ALIMENTS.values()))

    detections = [
        {"nom": resultat.names[int(boite.cls)], "confiance": float(boite.conf)}
        for boite in resultat.boxes
    ]

    image_bgr = resultat.plot(masks=False)
    image_annotee = Image.fromarray(image_bgr[..., ::-1].copy())  # BGR -> RGB
    return image_annotee, detections


# Test rapide : python detection.py photo.jpg
if __name__ == "__main__":
    chemin = sys.argv[1] if len(sys.argv) > 1 else "photo.jpg"
    image_annotee, detections = detecter(chemin)
    image_annotee.save("resultat.jpg")

    if not detections:
        print("Aucun aliment détecté.")
    for d in detections:
        print(f"{d['nom']} : {d['confiance']:.0%}")
    print("Image annotée enregistrée dans resultat.jpg")