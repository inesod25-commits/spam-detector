"""Teste le modèle sur tes propres messages.

Utilisation :
    python src/predict.py "Congratulations! You won a free iPhone, call now"
    python src/predict.py            (mode interactif)
"""
import sys

import joblib

from train import MODEL_PATH


def predict(model, message):
    proba_spam = model.predict_proba([message])[0][1]
    label = "SPAM" if proba_spam >= 0.5 else "ham (normal)"
    return label, proba_spam


def main():
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print("Aucun modèle trouvé. Lance d'abord : python src/train.py")
        sys.exit(1)

    if len(sys.argv) > 1:
        label, p = predict(model, " ".join(sys.argv[1:]))
        print(f"{label}  (probabilité de spam : {p:.0%})")
        return

    print("Écris un message (ou 'q' pour quitter) :")
    while True:
        message = input("> ").strip()
        if message.lower() in ("q", "quit", "exit"):
            break
        if message:
            label, p = predict(model, message)
            print(f"  -> {label}  (probabilité de spam : {p:.0%})")


if __name__ == "__main__":
    main()
