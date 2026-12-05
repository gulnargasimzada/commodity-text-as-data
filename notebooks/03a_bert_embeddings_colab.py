# Step 3a: compute BERT embeddings on a Google Colab T4 GPU.
# Produces data/processed/bert_embeddings_bert-base-uncased.npy, which 03_bert.ipynb loads as a cache.
# Same model and settings as 03_bert.ipynb, section 3.1; run on GPU because CPU took >2 hours.
# Compute BERT embeddings for 'commodity' on a Colab GPU (same settings as 03_bert.ipynb)
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from google.colab import files

uploaded = files.upload()   # select data/processed/commodity_contexts.csv from your computer
data = pd.read_csv("commodity_contexts.csv")

MODEL_NAME = "bert-base-uncased"
TARGET = "commodity"
BATCH_SIZE = 64
MAX_LEN = 512

def build_input(left, right):
    left = left if isinstance(left, str) else ""
    right = right if isinstance(right, str) else ""
    text = (left + " " if left else "") + TARGET + (" " + right if right else "")
    start = len(left) + 1 if left else 0
    return text, start, start + len(TARGET)

inputs = [build_input(l, r) for l, r in zip(data["left"], data["right"])]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME, output_hidden_states=True).to(device).eval()

emb = np.full((len(inputs), model.config.hidden_size), np.nan, dtype=np.float32)
t0 = time.time()
for b in range(0, len(inputs), BATCH_SIZE):
    batch = inputs[b:b + BATCH_SIZE]
    enc = tokenizer([t for t, _, _ in batch], return_offsets_mapping=True, truncation=True,
                    max_length=MAX_LEN, padding=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping").numpy()
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
    layers = torch.stack(out.hidden_states[-4:]).mean(dim=0).cpu().numpy()
    for i, (_, s, e) in enumerate(batch):
        idx = [j for j, (a, z) in enumerate(offsets[i]) if z > a and a < e and z > s]
        if idx:
            emb[b + i] = layers[i, idx].mean(axis=0)

print(f"Done in {time.time() - t0:.0f}s, shape {emb.shape}, missing {np.isnan(emb).any(axis=1).sum()}")
out_name = f"bert_embeddings_{MODEL_NAME.replace('/', '_')}.npy"
np.save(out_name, emb)
files.download(out_name)