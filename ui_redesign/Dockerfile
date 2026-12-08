# ConvoSense demo UI: container for Google Cloud Run (or any Docker host).
# Build from the REPOSITORY ROOT, because the UI reuses app/convosense_tone.py and outputs/phase3/:
#   docker build -f ui_redesign/Dockerfile -t convosense-ui .
#   docker run -p 7860:7860 convosense-ui
# Then open http://localhost:7860
#
# Everything the app needs is inside the image: the model weights, the train / validation / test
# files and the leaderboard results. It makes no network calls at runtime, so it runs the same
# on a laptop and in the cloud.
FROM python:3.11-slim

WORKDIR /srv
COPY ui_redesign/requirements.txt ui_redesign/requirements.txt
RUN pip install --no-cache-dir -r ui_redesign/requirements.txt

# Download the model when the image is built, so a new instance starts without a 500 MB download.
ENV MODEL_ID=Lucifix/convosense-tone-roberta \
    HF_HOME=/srv/hf-cache \
    GRADIO_ANALYTICS_ENABLED=False \
    PYTHONUNBUFFERED=1
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_ID}')"
# From here on, use only the files baked into the image.
ENV HF_HUB_OFFLINE=1

# Same folder layout as the repository, so the app finds its files the same way it does locally.
COPY app/convosense_tone.py app/convosense_tone.py
COPY outputs/phase3/candidates_validation.csv outputs/phase3/leaderboard_full_test.csv outputs/phase3/
COPY ui_redesign/app.py ui_redesign/participant_code_links.csv ui_redesign/
COPY ui_redesign/dataset ui_redesign/dataset
# Save the model's answers on the 101 test conversations now, so the Dataset tab opens instantly
# (about 30 s of CPU work otherwise). Skipped if the saved file already matches the model.
RUN python -c "import sys; sys.path.insert(0, 'ui_redesign'); import app; app.test_predictions()"

# Cloud Run tells the container which port to listen on in $PORT (the app reads it; default 7860).
EXPOSE 7860
CMD ["python", "ui_redesign/app.py"]
