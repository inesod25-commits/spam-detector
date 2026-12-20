# Spam Detector 📩

Petit projet d'intelligence artificielle qui détecte si un SMS est un **spam** ou un message **normal (ham)**, avec Python et scikit-learn.

## Le dataset

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) : 5 572 SMS en anglais étiquetés `ham` ou `spam` (5 169 après suppression des doublons, dont environ 13 % de spam).

## Comment ça marche

1. **Nettoyage** (`src/preprocess.py`) : minuscules, suppression de la ponctuation, et remplacement des liens, numéros de téléphone, montants et nombres par des mots génériques (`urltoken`, `phonetoken`, `moneytoken`, `numtoken`).
2. **Vectorisation TF-IDF** : chaque message devient un vecteur de nombres qui indique quels mots (et paires de mots) il contient et à quel point ils sont rares dans le dataset.
3. **Classification** (`src/train.py`) : deux modèles sont entraînés sur 80 % des messages, comparés sur les 20 % restants, et le meilleur est sauvegardé.
4. **Prédiction** (`src/predict.py`) : on charge le modèle et on teste n'importe quel message.

## Résultats (sur 1 034 messages de test)

| Modèle | Exactitude | F1 (spam) | Spam ratés | Faux spam |
|---|---|---|---|---|
| Naive Bayes | 98,9 % | 0,957 | 8 / 131 | 3 / 903 |
| **Régression logistique** | **99,1 %** | **0,965** | 7 / 131 | 2 / 903 |

L'exactitude seule ne suffit pas : un modèle qui dirait toujours « ham » aurait déjà 87 %. C'est pour ça qu'on regarde aussi le **score F1** et la **matrice de confusion**.

## Installation et utilisation

```bash
pip install -r requirements.txt

# Explorer les données
python data/explore.py

# Entraîner les modèles (crée models/spam_model.joblib)
python src/train.py

# Tester un message
python src/predict.py "Congratulations! You have won a £1000 prize. Call now"

# Ou en mode interactif
python src/predict.py
```

Exemple :

```
$ python src/predict.py "Hey, are we still meeting for lunch tomorrow?"
ham (normal)  (probabilité de spam : 1%)
```

## Structure

```
spam-detector/
├── data/
│   ├── SMSSpamCollection   # le dataset
│   └── explore.py          # exploration des données
├── src/
│   ├── preprocess.py       # chargement + nettoyage du texte
│   ├── train.py            # entraînement et comparaison des modèles
│   └── predict.py          # prédiction sur de nouveaux messages
├── models/                 # modèle sauvegardé (non versionné)
└── requirements.txt
```

## Limites

- Le modèle est entraîné sur des SMS **en anglais** : il ne marchera pas bien sur des messages en français ou en arabe.
- Le dataset date des années 2000-2010 : les arnaques récentes (faux colis, faux comptes bancaires) peuvent lui échapper.

## Auteure

Ines Oudinat — L3 ISIL, USTO-MB
