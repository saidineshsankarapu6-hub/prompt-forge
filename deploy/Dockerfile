# PromptForge - container for free-tier hosting (Render, Cloud Run, Koyeb...)
#
# Runs inference on the quantised ONNX export, so torch is never installed.
# Peak memory is ~250 MB, which fits a free 512 MB instance.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PORT=8000

WORKDIR /app

COPY deploy/requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY promptforge/ ./promptforge/
COPY web/ ./web/

# The exported model. Absent at build time, the app serves the rule-based
# engine instead of failing - which is what keeps it usable while training
# is still running.
COPY model_onnx* ./model_onnx/

EXPOSE 8000
CMD ["sh", "-c", "python -m uvicorn promptforge.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
