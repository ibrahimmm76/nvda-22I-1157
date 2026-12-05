# Render.com image for the app only (dashboard + API + agent). Render cannot mount volumes or
# run compose, so the DVC-tracked dataset is materialised at build time from the packaged
# content-addressed DVC store (dvc_store/files/md5/<2>/<30>), and its md5 is verified.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app/src MPLCONFIGDIR=/tmp
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY src/ src/
COPY data/nvda.csv.dvc /tmp/nvda.csv.dvc
COPY dvc_store/ /tmp/dvc_store/
RUN python -c "import re,hashlib,shutil,os; m=re.search(r'md5: ([0-9a-f]{32})', open('/tmp/nvda.csv.dvc').read()).group(1); src=f'/tmp/dvc_store/files/md5/{m[:2]}/{m[2:]}'; os.makedirs('/data', exist_ok=True); shutil.copy(src, '/data/nvda.csv'); assert hashlib.md5(open('/data/nvda.csv','rb').read()).hexdigest()==m; print('dataset md5 ok', m)" \
 && rm -rf /tmp/dvc_store \
 && useradd --uid 10001 --create-home app && mkdir -p /state /evidence && chown -R app:app /state /evidence /app
USER app
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn nvda.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
