# models/build_training_data.py
import os
import torch
import sys

sys.path.append(".")

from preprocess.extract_flows import extract_flows_from_pcap
from preprocess.packet_tokenizer import tokenize_dataframe

DATASETS = [
    "data/iscx_vpn/PCAP",
    "data/ustc_tfc2016/PCAP"
]

X = []
y = []

def label_from_name(fname):
    fname = fname.lower()
    if "vpn" in fname:
        return 2   # VPN
    if any(k in fname for k in ["youtube", "netflix", "vimeo", "video", "audio", "spotify"]):
        return 1   # Streaming
    return 0       # Browsing

for folder in DATASETS:
    for file in os.listdir(folder):
        if not file.endswith(".pcap"):
            continue

        path = os.path.join(folder, file)

        if os.path.getsize(path) / (1024 * 1024) > 50:
            continue

        df = extract_flows_from_pcap(path)
        tokens = tokenize_dataframe(df)

        X.append(tokens)
        y.append(label_from_name(file))

X = torch.tensor(X)
y = torch.tensor(y)

torch.save((X, y), "results/train_data.pt")
print("Training data saved:", X.shape, y.shape)
