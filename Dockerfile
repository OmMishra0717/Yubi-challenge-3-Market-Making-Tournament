FROM python:3.10.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip==24.0 \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir pytest==8.3.5

COPY src/ ./src/
COPY tests/ ./tests/
COPY Makefile README.md SUBMISSION.md ./

CMD ["python", "-m", "src.cli", "run"]

