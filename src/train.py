"""Entraîne et compare deux modèles, puis sauvegarde le meilleur."""
import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocess import clean_text, load_data

MODEL_PATH = "models/spam_model.joblib"


def build_pipeline(classifier):
    """Un pipeline = nettoyage du texte -> transformation en nombres (TF-IDF) -> classifieur."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=2)),
        ("clf", classifier),
    ])


def main():
    df = load_data()

    # 80 % des messages pour apprendre, 20 % pour tester sur des messages jamais vus.
    # stratify garde la même proportion de spam dans les deux parties.
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
    )

    models = {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Régression logistique": LogisticRegression(C=10, class_weight="balanced", max_iter=1000),
    }

    best_name, best_model, best_f1 = None, None, -1
    for name, clf in models.items():
        pipe = build_pipeline(clf)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        f1 = f1_score(y_test, y_pred)

        print("=" * 50)
        print(name)
        print("=" * 50)
        print(f"Exactitude (accuracy) : {accuracy_score(y_test, y_pred):.3f}")
        print(f"Score F1 (spam)       : {f1:.3f}")
        print("Matrice de confusion [[ham bien classés, ham pris pour spam],")
        print("                      [spam ratés, spam détectés]] :")
        print(confusion_matrix(y_test, y_pred))
        print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

        if f1 > best_f1:
            best_name, best_model, best_f1 = name, pipe, f1

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"Meilleur modèle : {best_name} (F1 = {best_f1:.3f}) -> sauvegardé dans {MODEL_PATH}")


if __name__ == "__main__":
    main()
