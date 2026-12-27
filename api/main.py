from fastapi import FastAPI

app = FastAPI(title="Heart Disease Predictor API")


@app.get("/health")
def health():
    return {"status": "ok"}