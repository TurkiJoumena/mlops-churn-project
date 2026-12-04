import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ==========================================
# 1. PREPARATION DES DONNEES
# ==========================================


def prepare_data(file_path):

    # Chargement du dataset
    df = pd.read_csv(file_path)

    # Suppression des colonnes inutiles
    df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

    # Séparation des variables explicatives et de la cible
    X = df.drop(columns=["Exited"])
    y = df["Exited"]

    # Colonnes catégorielles
    categorical_features = [
        "Geography",
        "Gender",
    ]

    # Colonnes numériques
    numerical_features = [
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]

    # Transformation des variables
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            (
                "numerical",
                "passthrough",
                numerical_features,
            ),
        ]
    )

    # Division des données en apprentissage et test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
    )


# ==========================================
# 2. ENTRAINEMENT DU MODELE
# ==========================================


def train_model(X_train, y_train, preprocessor):

    # Création du modèle Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
    )

    # Création du pipeline Machine Learning
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    # Entraînement
    pipeline.fit(X_train, y_train)

    print("Entraînement terminé avec succès.")

    return pipeline


# ==========================================
# 3. EVALUATION DU MODELE
# ==========================================


def evaluate_model(model, X_test, y_test):

    # Prédictions
    y_pred = model.predict(X_test)

    # Calcul de la précision
    accuracy = accuracy_score(y_test, y_pred)

    print("\nRésultats de l'évaluation :")
    print("----------------------------")

    print(f"Accuracy : {accuracy:.3f}")

    print("\nMatrice de confusion :")
    print(confusion_matrix(y_test, y_pred))

    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred))


# ==========================================
# 4. SAUVEGARDE DU MODELE
# ==========================================


def save_model(model, file_path):

    joblib.dump(model, file_path)

    print(f"Modèle sauvegardé dans : {file_path}")


# ==========================================
# 5. CHARGEMENT DU MODELE
# ==========================================


def load_model(file_path):

    model = joblib.load(file_path)

    print(f"Modèle chargé depuis : {file_path}")

    return model
