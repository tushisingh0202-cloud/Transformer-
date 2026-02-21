# preprocess/packet_tokenizer.py
import pandas as pd

def bucket_packet_size(size):
    if size < 200: return 1
    if size < 800: return 2
    return 3

def bucket_gap(gap):
    if gap < 0.001: return 1
    if gap < 0.01: return 2
    return 3

def tokenize_dataframe(df, max_len=128):
    tokens = []

    for _, row in df.iterrows():
        token = (
            bucket_packet_size(row["packet_size"]) * 10 +
            bucket_gap(row["gap"])
        )
        tokens.append(token)

    if len(tokens) > max_len:
        tokens = tokens[:max_len]
    else:
        tokens += [0] * (max_len - len(tokens))

    return tokens
