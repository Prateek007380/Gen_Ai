
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import BertForMaskedLM, BertTokenizerFast
import torch

app = FastAPI(
    title="My BERT Encoder API",
    description="API for testing my trained BERT model",
    version="1.0"
)

MODEL_DIR = "./bert_finetuned"

print("Loading BERT model...")

tokenizer = BertTokenizerFast.from_pretrained(MODEL_DIR)
model = BertForMaskedLM.from_pretrained(MODEL_DIR)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)
model.eval()

print("BERT model loaded successfully!")


class TextRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {
        "message": "BERT Encoder API is running",
        "swagger": "/docs"
    }


@app.post("/predict")
def predict(request: TextRequest):

    text = request.text

    if "[MASK]" not in text:
        return {
            "error": "Please include [MASK] in your sentence"
        }

    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    mask_position = (
        inputs["input_ids"] == tokenizer.mask_token_id
    ).nonzero(as_tuple=True)[1][0]

    logits = outputs.logits[0, mask_position]

    top_predictions = torch.topk(logits, 5)

    predictions = []

    for token_id in top_predictions.indices:

        word = tokenizer.decode(
            [token_id.item()]
        )

        predictions.append(word)

    return {
        "input": text,
        "predictions": predictions
    }
