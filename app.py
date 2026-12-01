import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LOCAL_MODEL = Path(__file__).resolve().parent / "model"


@lru_cache(maxsize=1)
def load_model(model_source):
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSequenceClassification.from_pretrained(model_source)
    model.eval()
    return tokenizer, model


def classify(message):
    message = (message or "").strip()
    if not message:
        return None, "Enter a support message first."

    model_source = os.environ.get("MODEL", str(LOCAL_MODEL))
    tokenizer, model = load_model(model_source)
    inputs = tokenizer(message, truncation=True, max_length=128, return_tensors="pt")

    with torch.inference_mode():
        probabilities = model(**inputs).logits[0].softmax(dim=0).tolist()

    scores = {
        model.config.id2label[index]: probability
        for index, probability in enumerate(probabilities)
    }
    return scores, ""


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(label="Support message", lines=3),
    outputs=[
        gr.Label(label="Queue scores", num_top_classes=4),
        gr.Textbox(label="Status", interactive=False),
    ],
    title="Lakeshore Bike Share Ticket Sorter",
)

if __name__ == "__main__":
    demo.launch()
