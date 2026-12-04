
from sklearn.dummy import DummyClassifier

from model_pipeline import save_model, load_model


def test_save_and_load_model(tmp_path):
    # Créer et entraîner un petit modèle de test
    model = DummyClassifier(strategy="most_frequent")
    model.fit([[0], [1]], [0, 1])

    # Chemin temporaire pour sauvegarder le modèle
    file_path = tmp_path / "test_model.pkl"

    # Sauvegarder le modèle
    save_model(model, str(file_path))

    # Vérifier que le fichier existe
    assert file_path.exists()

    # Charger le modèle
    loaded_model = load_model(str(file_path))

    # Vérifier que le modèle chargé fonctionne
    predictions = loaded_model.predict([[0], [1]])

    assert len(predictions) == 2
