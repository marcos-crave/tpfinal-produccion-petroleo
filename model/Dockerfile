FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY serve.py .

EXPOSE 8081
ENV PORT=8081

HEALTHCHECK --interval=5s --timeout=3s --start-period=30s --retries=10 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/healthz' % os.environ.get('PORT', '8081'), timeout=2)"]

CMD ["python", "serve.py"]
