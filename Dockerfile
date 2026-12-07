FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 HF_HOME=/srv/.hf
COPY requirements.txt requirements-ml.txt ./
# Build with --build-arg WITH_ML=1 for semantic embeddings, cross-encoder reranker and the Gemini SDK.
# Models are downloaded at build time, so the running container needs no Hugging Face access.
ARG WITH_ML=0
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$WITH_ML" = "1" ]; then \
      pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-ml.txt \
      && python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2'); CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')"; \
    fi
COPY app app
COPY static static
COPY data data
RUN useradd -m app && chown -R app /srv
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
