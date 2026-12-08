---
title: ConvoSense Customer Tone
emoji: 💬
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
models:
- Lucifix/convosense-tone-roberta
datasets:
- Lucifix/convosense-customer-tone
short_description: Classify the customer's tone in a support conversation
---

# ConvoSense: customer tone classifier

Paste the customer's last message from a customer-support conversation (and, optionally, the earlier turns).
The app predicts one of five tones (appreciative, neutral, help-seeking, frustrated, escalatory) and shows the
model's confidence for each.

This folder is the Gradio app. The full user guide, the code that trained the model, and the dataset and model
cards are in the project repository: https://github.com/VenkatRepaka/CONVOSENSE

Run it on your own computer:

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860. The model (about 500 MB) downloads from the Hugging Face Hub the first time.
