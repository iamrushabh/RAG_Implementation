# TechNova HR Assistant: the container (a box with Python, the libraries, the models, the database and the app)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/models \
    PIP_DEFAULT_TIMEOUT=300

# A normal user (not "root"): safer, the industry standard
RUN useradd --create-home appuser && mkdir -p /app/models && chown -R appuser /app
WORKDIR /app

# 1. Libraries (the small CPU-only torch first, then the rest)
COPY rag_chatbot/Step_9_Deploy_Azure/requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# 2. The models, downloaded once while building
USER appuser
COPY --chown=appuser rag_chatbot/Step_9_Deploy_Azure/download_models.py .
RUN python download_models.py
ENV HF_HUB_OFFLINE=1

# 3. The app, the chatbot code and the database (.dockerignore decides which files)
COPY --chown=appuser . .

WORKDIR /app/rag_chatbot/Step_9_Deploy_Azure
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "business_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
