FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .

COPY knowledge_base ./knowledge_base
COPY static ./static
COPY tests ./tests

# Train at build time so the image ships with its model and starts instantly.
RUN mkdir -p models reports && python -m triage.train && python -m triage.evaluate_retrieval

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn triage.api:app --host 0.0.0.0 --port ${PORT}"]
