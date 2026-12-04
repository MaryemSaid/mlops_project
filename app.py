
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, load_scaler, predict

# Chemin du modèle
MODEL_PATH = "model.joblib"

# Création de l'application FastAPI
app = FastAPI()

# Chargement du modèle et du scaler au démarrage
model = load_model()
scaler = load_scaler()


# Schéma des données attendues
class ChurnInput(BaseModel):
    CreditScore: int
    Gender: int
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


# Route de prédiction
@app.post("/predict")
def predict_churn(data: ChurnInput):
    try:
        features = [
            data.CreditScore,
            data.Gender,
            data.Age,
            data.Tenure,
            data.Balance,
            data.NumOfProducts,
            data.HasCrCard,
            data.IsActiveMember,
            data.EstimatedSalary
        ]

        result = predict(model, scaler, features)

        return {"prediction": result}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
