"""Chargement et nettoyage des données SMS."""
import re
import string

import pandas as pd

DATA_PATH = "data/SMSSpamCollection"


def load_data(path=DATA_PATH):
    """Charge le dataset : une colonne 'label' (ham/spam) et une colonne 'text'."""
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"])
    df = df.drop_duplicates()
    # On transforme les étiquettes en nombres : 0 = ham (normal), 1 = spam
    df["target"] = (df["label"] == "spam").astype(int)
    return df


def clean_text(text):
    """Nettoie un message pour que le modèle se concentre sur les mots utiles."""
    text = text.lower()
    # On remplace les liens, les numéros de téléphone et les montants par des
    # mots génériques : peu importe LE numéro, ce qui compte c'est qu'il y en a un.
    text = re.sub(r"(https?://\S+|www\.\S+)", " urltoken ", text)
    text = re.sub(r"[£$€]\s?\d+([.,]\d+)?|\d+([.,]\d+)?\s?[£$€]", " moneytoken ", text)
    text = re.sub(r"\b\d{5,}\b", " phonetoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    # On enlève la ponctuation et les espaces en trop
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    return " ".join(text.split())


if __name__ == "__main__":
    df = load_data()
    print("Messages après suppression des doublons :", len(df))
    for msg in df["text"].head(3):
        print("AVANT :", msg)
        print("APRÈS :", clean_text(msg))
        print()
