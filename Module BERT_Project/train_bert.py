
from datasets import load_dataset
from transformers import (
    BertConfig,
    BertForMaskedLM,
    BertTokenizerFast,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments
)
import torch
import time

# ==========================================
# 1. Load a SMALL amount of TinyStories
# ==========================================

print("Loading TinyStories in streaming mode...")

raw_dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train",
    streaming=True
)

# Fetch only 500 stories, not the full dataset
small_dataset = raw_dataset.take(500)

print("Dataset prepared!")


# ==========================================
# 2. Load Tokenizer
# ==========================================

print("Loading tokenizer...")

tokenizer = BertTokenizerFast.from_pretrained(
    "bert-base-uncased"
)

print("Tokenizer loaded!")


# ==========================================
# 3. Create a SMALL BERT Model
# ==========================================

config = BertConfig(
    vocab_size=len(tokenizer),
    hidden_size=64,
    num_hidden_layers=2,
    num_attention_heads=2,
    intermediate_size=256,
    max_position_embeddings=64,
    pad_token_id=tokenizer.pad_token_id
)

model = BertForMaskedLM(config)

print("Small BERT model created!")


# ==========================================
# 4. Tokenize Dataset
# ==========================================

def tokenize_function(example):

    return tokenizer(
        example["text"],
        truncation=True,
        max_length=64,
        padding="max_length"
    )


tokenized_dataset = small_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

print("Tokenization ready!")


# ==========================================
# 5. MLM Data Collator
# ==========================================

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=0.15
)


# ==========================================
# 6. Training Configuration
# ==========================================

MODEL_DIR = "./tiny_bert_model"

training_args = TrainingArguments(
    output_dir=MODEL_DIR,

    max_steps=30,

    per_device_train_batch_size=4,

    learning_rate=5e-4,

    weight_decay=0.01,

    logging_steps=5,

    save_steps=30,

    save_total_limit=1,

    report_to="none",

    dataloader_num_workers=0,

    fp16=False
)


# ==========================================
# 7. Trainer
# ==========================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator
)


# ==========================================
# 8. Start Training
# ==========================================

print("Starting BERT training...")

start_time = time.time()

trainer.train()

end_time = time.time()

print("Training completed!")

print(
    "Training time:",
    round(end_time - start_time, 2),
    "seconds"
)


# ==========================================
# 9. Save Model
# ==========================================

model.save_pretrained(MODEL_DIR)

tokenizer.save_pretrained(MODEL_DIR)

print("Model saved at:", MODEL_DIR)


# ==========================================
# 10. Test Model
# ==========================================

print("Loading trained model...")

model = BertForMaskedLM.from_pretrained(MODEL_DIR)

tokenizer = BertTokenizerFast.from_pretrained(MODEL_DIR)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)

model.eval()


# ==========================================
# 11. Predict Masked Word
# ==========================================

def predict_masked_word(sentence):

    inputs = tokenizer(
        sentence,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():

        outputs = model(**inputs)

    logits = outputs.logits

    mask_positions = (
        inputs["input_ids"] == tokenizer.mask_token_id
    ).nonzero(as_tuple=True)[1]

    if len(mask_positions) == 0:

        print("Please include [MASK] in the sentence.")

        return

    mask_logits = logits[0, mask_positions[0]]

    top_predictions = torch.topk(
        mask_logits,
        k=5
    )

    print("\nInput:", sentence)

    print("\nPredicted words:")

    for token_id in top_predictions.indices:

        word = tokenizer.decode(
            [token_id.item()]
        )

        print(word)


# ==========================================
# 12. Run Test
# ==========================================

predict_masked_word(
    "The cat drinks [MASK]."
)

predict_masked_word(
    "The boy is playing with a [MASK]."
)

predict_masked_word(
    "The sun is [MASK]."
)
