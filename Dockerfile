# LogPulse Day 2: dashboard + agents in one container. Code and trained models are baked in; the precomputed
# tables (about 260 MB) are mounted read-only at /app/data/day2. See docs/DEPLOY.md.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LP2_TMP=/tmp/lp2

# LightGBM needs the OpenMP runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app/day2
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY app ./app
COPY lp2 ./lp2
COPY reports ./reports
COPY models ./models
COPY playbook ./playbook

RUN useradd --create-home --uid 10001 logpulse && mkdir -p /tmp/lp2 && chown logpulse /tmp/lp2
USER logpulse

EXPOSE 8802
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8802/api/health', timeout=4)" || exit 1
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8802"]
