FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/clean.py ./src/clean.py

# Данные монтируются через volume, не копируются в образ
CMD ["python", "src/clean.py"]
