# Container for Google Cloud Run (or any Docker host). Build from this folder:
#   docker build -t convosense-app .
#   docker run -p 7860:7860 convosense-app
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py convosense_tone.py ./

# Download the model from the Hugging Face Hub when the image is built, so a
# new instance starts without waiting for a 500 MB download.
ENV MODEL_ID=Lucifix/convosense-tone-roberta \
    HF_HOME=/app/hf-cache \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_ANALYTICS_ENABLED=False
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_ID}')"

# Cloud Run tells the container which port to listen on in $PORT.
CMD ["sh", "-c", "GRADIO_SERVER_PORT=${PORT:-7860} python app.py"]
