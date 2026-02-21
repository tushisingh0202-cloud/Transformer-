# models/batch_infer.py
import os
import sys
import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from transformer_model import ETBERTInspiredTransformer
from preprocess.extract_flows import extract_flows_from_pcap
from preprocess.packet_tokenizer import tokenize_dataframe

DATASETS = {
    "ISCX_VPN": "data/iscx_vpn/PCAP",
    "USTC_TFC2016": "data/ustc_tfc2016/PCAP"
}

LABELS = {
    0: "Browsing",
    1: "Streaming",
    2: "VPN"
}

model = ETBERTInspiredTransformer()
model.load_state_dict(torch.load("results/model.pth"))
model.eval()

print("\n🔍 Batch Encrypted Traffic Classification\n")

for dataset, folder in DATASETS.items():
    print(f"📁 Dataset: {dataset}")
    print("-" * 50)

    for file in os.listdir(folder):
        if not file.endswith(".pcap"):
            continue

        pcap_path = os.path.join(folder, file)

        # Skip huge files (demo safety)
        if os.path.getsize(pcap_path) / (1024 * 1024) > 50:
            print(f"{file:35s} → Skipped (large)")
            continue

        # 🔥 TRUE BATCH PREPROCESSING
        df = extract_flows_from_pcap(pcap_path)
        tokens = tokenize_dataframe(df)


        x = torch.tensor([tokens])

        with torch.no_grad():
            pred = model(x)
            cls = pred.argmax(dim=1).item()

        print(f"{file:35s} → {LABELS[cls]}")

    print()
