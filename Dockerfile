# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src MPLCONFIGDIR=/tmp
WORKDIR /app

# dependencies first for layer caching
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

COPY src/ src/
COPY tests/ tests/
COPY pytest.ini Makefile ./

# non-root runtime user; volume mount points owned by it so named volumes inherit ownership
RUN useradd --uid 10001 --create-home app \
 && mkdir -p /state /evidence /data \
 && chown -R app:app /state /evidence /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health',timeout=2).status==200 else 1)"
CMD ["uvicorn", "nvda.api:app", "--host", "0.0.0.0", "--port", "8000"]
