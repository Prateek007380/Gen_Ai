from tokenizers import Tokenizer,decoders
from tokenizers.models import WordPiece
from tokenizers.trainers import WordPieceTrainer
from tokenizers.pre_tokenizers import Whitespace

tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
trainer = WordPieceTrainer(vocal_size=30,special_tokens=["[UNK]", "[PAD]"])
tokenizer.pre_tokenizer = Whitespace()
tokenizer.decoder = decoders.WordPiece()  #we get tokens with double hash to remove that double hash we need to use this lines of code 
tokenizer.train(["words.txt"], trainer)

tokenizer.enable_padding(length=15, pad_token="[PAD]")

text = "I am playing played player players"
response = tokenizer.encode(text)

tokens = response.tokens
token_ids = response.ids
decoded_text = tokenizer.decode(token_ids,skip_special_tokens=False)
token_count = len(tokens)
attention_mask = response.attention_mask

print()
print("Tokens:", tokens)
print("Token IDs:", token_ids)
print("Decoded Text:", decoded_text)
print("Token Count:", token_count)
print("Attention Mask:", attention_mask)