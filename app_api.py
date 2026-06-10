from fastapi import FastAPI
from fastapi.responses import JSONResponse
from src.predictor import predict_match

app = FastAPI(title="WorldCup AI API", description="Kuantitatif Futbol Tahmin Motoru")

@app.post("/predict")
def api_predict(home: str, away: str, neutral: int = 1, weight: float = 3.0):
    result = predict_match(home=home, away=away, is_neutral=neutral, tournament_weight=weight, return_shap=False)
    
    if result:
        return JSONResponse(content=result)
    return JSONResponse(content={"error": "Tahmin motoru çalıştırılamadı."}, status_code=500)

# Çalıştırmak için terminale: uvicorn app_api:app --reload