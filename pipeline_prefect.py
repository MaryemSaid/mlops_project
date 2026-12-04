import subprocess
import sys

from prefect import flow, task

# Importation des fonctions existantes depuis main.py
from main import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model
)


# ============================
# 1. DEFINITION DES TASKS
# ============================

@task(name="install-dependencies")
def install_dependencies():
    print("Installation des dependances...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True
    )


@task(name="prepare-data")
def prepare_data_task():
    print("Preparation des donnees...")
    return prepare_data()


@task(name="train-model")
def train_model_task(x_train, y_train):
    print("Entrainement du modele...")
    return train_model(x_train, y_train)


@task(name="save-model")
def save_model_task(model):
    print("Sauvegarde du modele...")
    save_model(model)


@task(name="load-model")
def load_model_task():
    print("Chargement du modele...")
    return load_model()


@task(name="evaluate-model")
def evaluate_model_task(model, x_test, y_test):
    print("Evaluation du modele...")
    evaluate_model(model, x_test, y_test)

@task(name="start-api")
def start_api_task():
    print("Demarrage de l'API FastAPI...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--reload",
            "--host",
            "0.0.0.0",
            "--port",
            "8000"
        ],
        check=True
    )
# ============================
# 2. DEFINITION DES FLOWS
# ============================

@flow(name="train")
def train_flow():
    data = prepare_data_task()
    x_train, x_test, y_train, y_test = data

    model = train_model_task(x_train, y_train)

    return model


@flow(name="evaluate")
def evaluate_flow():
    data = prepare_data_task()
    x_train, x_test, y_train, y_test = data

    model = load_model_task()

    evaluate_model_task(model, x_test, y_test)


@flow(name="all")
def all_flow():
    install_dependencies()

    data = prepare_data_task()
    x_train, x_test, y_train, y_test = data

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    loaded_model = load_model_task()

    evaluate_model_task(loaded_model, x_test, y_test)


# ============================
# 3. EXECUTION DU PIPELINE
# ============================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="ML Pipeline avec Prefect"
    )

    parser.add_argument(
        "--flow",
        choices=["all", "train", "evaluate"],
        default="all"
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "train":
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()
