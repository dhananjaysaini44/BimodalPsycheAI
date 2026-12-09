FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple "torch>=2.6.0" \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data
COPY models ./models
RUN python -c "import json, pathlib; root=pathlib.Path('/app/models'); manifest=json.loads((root/'manifest.json').read_text()); missing=[entry.get('file') for entry in manifest.get('models', {}).values() if not (root/entry.get('file', '')).is_file()]; assert not missing, f'Missing model artifacts {missing}; run python ml-training/code/export_production_models.py before building.'"

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
