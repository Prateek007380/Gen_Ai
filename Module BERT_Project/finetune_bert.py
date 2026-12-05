
import torch
import time

from datasets import load_dataset
from transformers import (
    BertForMaskedLM,
    BertTokenizerFast,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments
)

# =========================================
# 1. Load PRETRAINED BERT
# =========================================

print("Loading pretrained BERT...")

MODEL_NAME = "bert-base-uncased"

tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)

model = BertForMaskedLM.from_pretrained(MODEL_NAME)

print("Pretrained model loaded!")


# =========================================
# 2. Load a small TinyStories dataset
# =========================================

print("Loading TinyStories...")

dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train",
    streaming=True
)

# Only use 500 stories
data = list(dataset.take(500))

print("Stories loaded:", len(data))


# =========================================
# 3. Convert text into tokens
# =========================================

print("Tokenizing...")

from datasets import Dataset

dataset = Dataset.from_list(data)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=64
    )

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=dataset.column_names
)

print("Tokenization completed!")


# =========================================
# 4. MLM Data Collator
# =========================================

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=0.15
)


# =========================================
# 5. Training Settings
# =========================================

OUTPUT_DIR = "./bert_finetuned"

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    max_steps=100,

    per_device_train_batch_size=4,

    learning_rate=2e-5,

    weight_decay=0.01,

    logging_steps=10,

    save_steps=100,

    save_total_limit=1,

    report_to="none",

    dataloader_num_workers=0,

    fp16=False,

    seed=42
)


# =========================================
# 6. Trainer
# =========================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator
)


# =========================================
# 7. Fine-tune
# =========================================

print("Starting fine-tuning...")

start = time.time()

trainer.train()

print("Training finished!")

print("Training time:", round(time.time() - start, 2), "seconds")


# =========================================
# 8. Save fine-tuned model
# =========================================

model.save_pretrained(OUTPUT_DIR)

tokenizer.save_pretrained(OUTPUT_DIR)

print("Model saved at:", OUTPUT_DIR)


# =========================================
# 9. Test predictions
# =========================================

model.eval()

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)


def predict(sentence):

    inputs = tokenizer(
        sentence,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    mask_position = (
        inputs["input_ids"] == tokenizer.mask_token_id
    ).nonzero(as_tuple=True)[1][0]

    predictions = outputs.logits[0, mask_position].topk(5)

    print("\nInput:", sentence)

    for token_id, score in zip(
        predictions.indices,
        predictions.values
    ):
        print(
            tokenizer.decode([token_id.item()]),
            "Score:",
            round(torch.softmax(
                outputs.logits[0, mask_position], dim=0
            )[token_id].item() * 100, 2),
            "%"
        )


predict("Birds can [MASK] in the sky.")
predict("Water freezes into [MASK].")
predict("The Earth revolves around the [MASK].")
