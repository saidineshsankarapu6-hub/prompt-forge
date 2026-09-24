# PromptForge - Hugging Face Space (Docker SDK)
#
# The app serves the built-in engine immediately and upgrades itself to the
# trained model whenever one has been promoted to the Hub, so the Space is
# useful from the first deploy rather than waiting for training to finish.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    TRANSFORMERS_NO_TF=1 \
    USE_TF=0 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/tmp/hf \
    PORT=7860

WORKDIR /app

# CPU-only torch keeps the image ~800 MB instead of ~3 GB of CUDA wheels
# that a Space's CPU runtime would never use.
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
      -r requirements.txt huggingface_hub

COPY promptforge/ ./promptforge/
COPY web/ ./web/
COPY serve.py .

EXPOSE 7860
CMD ["python", "-m", "uvicorn", "promptforge.api:app", "--host", "0.0.0.0", "--port", "7860"]
