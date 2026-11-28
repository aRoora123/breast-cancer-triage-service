
FROM python:3.12-slim

RUN useradd -m -u 1000 user

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user app/ ./app/
COPY --chown=user:user artifacts/ ./artifacts/

USER user

ENV MODEL_PATH=/app/artifacts/model.joblib
ENV MODEL_CARD_PATH=/app/artifacts/model_card.json
ENV PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
