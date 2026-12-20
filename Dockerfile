FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir \
    numpy pandas pyarrow scipy scikit-learn \
    fastapi "uvicorn[standard]" pydantic httpx python-dotenv \
    prometheus-client "langgraph>=0.2" "mlflow-skinny>=2.16,<3.0"

COPY src/ ./src/
COPY app/ ./app/
COPY data/processed/ ./data/processed/
COPY data/artifacts/ ./data/artifacts/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
