FROM python:3.14.4-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    APP_ENTRYPOINT=app.py \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check

COPY app.py app_scientific.py ./
COPY src/ ./src/
COPY models/corrected/ ./models/corrected/

COPY results/correction_weight_summary.csv ./results/
COPY results/correction_weight_age.csv ./results/
COPY results/corrected_shap_global.csv ./results/

EXPOSE 8080

CMD ["sh", "-c", "case \"$APP_ENTRYPOINT\" in app.py|app_scientific.py) ;; *) echo 'Invalid APP_ENTRYPOINT: expected app.py or app_scientific.py' >&2; exit 64 ;; esac; exec python -m streamlit run \"$APP_ENTRYPOINT\" --server.address=0.0.0.0 --server.port=\"${PORT:-8080}\" --server.headless=true --browser.gatherUsageStats=false"]
