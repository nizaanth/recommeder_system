## Simple Iris ML API (FastAPI + scikit-learn)

### Quickstart

1. Create and activate a virtualenv
```bash
python3 -m venv .venv && source .venv/bin/activate
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run the server
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

4. Try it out
- Health: `GET http://localhost:8000/health`
- Docs: `http://localhost:8000/docs`
- Predict: `POST http://localhost:8000/predict`

Example body:
```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

### Docker

```bash
docker build -t simple-iris-api .
docker run -p 8000:8000 simple-iris-api
```

### AWS EC2 (outline)
- Build and push an image to ECR or install Python on EC2 and run via `uvicorn`.
- Open inbound port 8000 on the instance security group.
- Use `curl` to call the `/predict` endpoint.

---

## Detailed Overview

### What this app is
- **Purpose**: FastAPI service that trains/loads a scikit-learn Iris classifier, serves predictions, and supports retraining.
- **Stack**: FastAPI, scikit-learn (RandomForest), pydantic, uvicorn, joblib. Docker-ready.

### Project layout
- `app/schemas.py`: Pydantic models for request/response bodies.
- `app/model.py`: Model lifecycle (train, load, predict, retrain) and persistence with joblib.
- `app/main.py`: FastAPI app, startup hook, routes.
- `requirements.txt`: Python dependencies.
- `Dockerfile`: Container image definition.
- `app_data/`: Model storage directory (created at runtime).

### API reference
- `GET /` → Welcome message.
- `GET /health` → Health status JSON.
- `POST /predict` → Predict Iris class label and probabilities.
- `POST /retrain` → Retrain model from scratch on Iris dataset.

### Predict API
Request body:
```json
{
  "sepal_length": 6.0,
  "sepal_width": 2.2,
  "petal_length": 4.0,
  "petal_width": 1.0
}
```
Example response:
```json
{
  "label": "versicolor",
  "probabilities": {
    "setosa": 0.0,
    "versicolor": 0.98,
    "virginica": 0.02
  }
}
```

### Retrain API
```bash
curl -X POST http://localhost:8000/retrain
```
Response:
```json
{
  "message": "Model retrained",
  "classes": ["setosa", "versicolor", "virginica"]
}
```

### Model lifecycle (how it works)
1. On startup, the app tries to load a saved model from `app_data/iris_rf.joblib`.
2. If not found, it trains a `RandomForestClassifier(n_estimators=200, random_state=42)` on the Iris dataset, evaluates, saves it to `app_data/`, and serves it.
3. `/predict` validates input, computes `predict_proba`, returns the best label and per-class probabilities.
4. `/retrain` deletes the saved model and trains a fresh one, then saves and serves it immediately.

### Docker deploy (local/ECR-ready)
```bash
docker build -t simple-iris-api .
docker run -p 8000:8000 simple-iris-api
```

### EC2 deployment options
Option A: Native uvicorn + systemd
1. Provision EC2 (Ubuntu), allow inbound port 8000 (or use a reverse proxy).
2. Install Python 3.11, create venv, `pip install -r requirements.txt`.
3. Create a systemd service (example):
```
[Unit]
Description=Simple Iris API
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/simple-model
Environment="PATH=/home/ubuntu/simple-model/.venv/bin"
ExecStart=/home/ubuntu/simple-model/.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
```
4. `sudo systemctl daemon-reload && sudo systemctl enable iris-api && sudo systemctl start iris-api`.

Option B: Docker/ECR
1. Build and tag the image for ECR.
2. Push to ECR, pull on EC2, and run: `docker run -d -p 8000:8000 <account>.dkr.ecr.<region>.amazonaws.com/simple-iris-api:tag`.

### Troubleshooting
- Port busy: `lsof -ti tcp:8000 | xargs -r kill -9`.
- Logs (when started via nohup): `tail -n 100 uvicorn.log`.
- Verify health: `curl http://localhost:8000/health`.

