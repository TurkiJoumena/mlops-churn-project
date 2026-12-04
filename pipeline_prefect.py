import argparse
import subprocess
import sys

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
)

# ==========================================
# FICHIERS A VERIFIER
# ==========================================

CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


# ==========================================
# 1. INSTALLATION DES DEPENDANCES
# ==========================================


@task(name="Installation des dependances")
def install_dependencies():

    print("Installation des dependances...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ],
        check=True,
    )


# ==========================================
# 2. PREPARATION DES DONNEES
# ==========================================


@task(name="Preparation des donnees")
def prepare_data_task():

    print("Preparation des donnees...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
    ) = prepare_data("Churn_Modelling.csv")

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
    )


# ==========================================
# 3. ENTRAINEMENT DU MODELE
# ==========================================


@task(name="Entrainement du modele")
def train_model_task(X_train, y_train, preprocessor):

    print("Entrainement du modele...")

    model = train_model(
        X_train,
        y_train,
        preprocessor,
    )

    return model


# ==========================================
# 4. SAUVEGARDE DU MODELE
# ==========================================


@task(name="Sauvegarde du modele")
def save_model_task(model):

    print("Sauvegarde du modele...")

    save_model(model, "churn_model.pkl")


# ==========================================
# 5. CHARGEMENT DU MODELE
# ==========================================


@task(name="Chargement du modele")
def load_model_task():

    print("Chargement du modele...")

    model = load_model("churn_model.pkl")

    return model


# ==========================================
# 6. EVALUATION DU MODELE
# ==========================================


@task(name="Evaluation du modele")
def evaluate_model_task(model, X_test, y_test):

    print("Evaluation du modele...")

    evaluate_model(
        model,
        X_test,
        y_test,
    )


# ==========================================
# 7. FORMATAGE AVEC BLACK
# ==========================================


@task(name="Formatage du code")
def format_code_task():

    print("Formatage du code avec Black...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "black",
            *CODE_FILES,
        ],
        check=True,
    )


# ==========================================
# 8. QUALITE DU CODE AVEC FLAKE8
# ==========================================


@task(name="Qualite du code")
def code_quality_task():

    print("Verification de la qualite avec Flake8...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=88",
            *CODE_FILES,
        ],
        check=True,
    )


# ==========================================
# 9. SECURITE AVEC BANDIT
# ==========================================


@task(name="Securite du code")
def code_security_task():

    print("Verification de la securite avec Bandit...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-q",
            "-s",
            "B404,B603",
            *CODE_FILES,
        ],
        check=True,
    )


# ==========================================
# 10. TESTS UNITAIRES AVEC PYTEST
# ==========================================


@task(name="Tests unitaires")
def unit_tests_task():

    print("Execution des tests unitaires avec Pytest...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "tests",
        ],
        check=True,
    )


# ==========================================
# 11. FLOW DE VERIFICATION DU CODE
# ==========================================


@flow(name="code")
def code_flow():

    format_code_task()

    code_quality_task()

    code_security_task()

    unit_tests_task()


# ==========================================
# 12. FLOW COMPLET
# ==========================================


@flow(name="all")
def all_flow():

    # Installation des dependances
    install_dependencies()

    # Verification du code
    code_flow()

    # Preparation des donnees
    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
    ) = prepare_data_task()

    # Entrainement
    model = train_model_task(
        X_train,
        y_train,
        preprocessor,
    )

    # Sauvegarde
    save_model_task(model)

    # Chargement
    loaded_model = load_model_task()

    # Evaluation
    evaluate_model_task(
        loaded_model,
        X_test,
        y_test,
    )


# ==========================================
# 13. FLOW D'ENTRAINEMENT
# ==========================================


@flow(name="train")
def train_flow():

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
    ) = prepare_data_task()

    model = train_model_task(
        X_train,
        y_train,
        preprocessor,
    )

    save_model_task(model)


# ==========================================
# 14. FLOW D'EVALUATION
# ==========================================


@flow(name="evaluate")
def evaluate_flow():

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
    ) = prepare_data_task()

    model = load_model_task()

    evaluate_model_task(
        model,
        X_test,
        y_test,
    )


# ==========================================
# 15. EXECUTION DU FLOW
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Pipeline MLOps avec Prefect")

    parser.add_argument(
        "--flow",
        type=str,
        choices=[
            "all",
            "train",
            "evaluate",
            "code",
        ],
        required=True,
        help="Flow a executer",
    )

    args = parser.parse_args()

    if args.flow == "all":

        all_flow()

    elif args.flow == "train":

        train_flow()

    elif args.flow == "evaluate":

        evaluate_flow()

    elif args.flow == "code":

        code_flow()
