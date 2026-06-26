FROM python:3.11-slim
WORKDIR /app

# Install system deps for psycopg2 and other native libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/data /app/logs

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8000 8501

# Default: run backend. Override CMD for frontend.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
