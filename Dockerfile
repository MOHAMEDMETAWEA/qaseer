# One container that runs the whole tool: ffmpeg, the pipeline and the web page.
# Works on Render (reads $PORT) and on a Hugging Face Docker Space (port 7860).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/tmp/hf \
    YT2SHORT_MAX_JOBS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg ca-certificates libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY . /app

EXPOSE 7860
CMD ["sh", "-c", "exec python -m uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --timeout-keep-alive 75"]
