# docker build -t retention-intelligence .
# docker run --rm -v ./data/raw:/app/data/raw:ro -v retention:/app/artifacts retention-intelligence all     (read, tune, learn and test, once)
# docker run --rm -p 8000:8000 -v retention:/app/artifacts retention-intelligence                           (the web service)
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++ libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV RETENTION_HOME=/app PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN pip install --no-cache-dir --no-deps . && useradd --create-home app && mkdir -p artifacts reports && chown app artifacts reports
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
ENTRYPOINT ["python", "-m", "retention_intelligence"]
CMD ["serve", "--host", "0.0.0.0"]
