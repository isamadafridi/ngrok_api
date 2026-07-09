from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from predictor import predict_url

app = FastAPI(
    title="URL Threat Detection API",
    version="1.0"
)

class URLRequest(BaseModel):
    url: str

@app.get("/")
def home():
    return {
        "status": "running",
        "message": "URL Threat Detection API"
    }

@app.post("/predict")
def predict(request: URLRequest):

    try:
        result = predict_url(request.url)
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))