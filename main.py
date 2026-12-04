import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
)


def main():
    # Configuration des arguments
    parser = argparse.ArgumentParser(
        description="Pipeline Machine Learning - Churn Modelling"
    )

    parser.add_argument(
        "--data",
        default="Churn_Modelling.csv",
        help="Chemin du dataset",
    )

    parser.add_argument(
        "--model",
        default="churn_model.pkl",
        help="Chemin de sauvegarde du modèle",
    )

    parser.add_argument(
        "--action",
        choices=["train", "load"],
        default="train",
        help="Action à effectuer : train ou load",
    )

    args = parser.parse_args()

    if args.action == "train":

        # Préparation des données
        (
            X_train,
            X_test,
            y_train,
            y_test,
            preprocessor,
        ) = prepare_data(args.data)

        print("Données préparées avec succès.")

        # Entraînement du modèle
        model = train_model(
            X_train,
            y_train,
            preprocessor,
        )

        print("Modèle entraîné avec succès.")

        # Sauvegarde du modèle
        save_model(model, args.model)

        print("Modèle sauvegardé avec succès.")

        # Évaluation du modèle
        evaluate_model(model, X_test, y_test)

    elif args.action == "load":

        # Préparation des données de test
        (
            X_train,
            X_test,
            y_train,
            y_test,
            preprocessor,
        ) = prepare_data(args.data)

        print("Données préparées avec succès.")

        # Chargement du modèle
        model = load_model(args.model)

        print("Modèle chargé avec succès.")

        # Évaluation du modèle chargé
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
