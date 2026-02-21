# models/transformer_model.py
import torch
import torch.nn as nn

class ETBERTInspiredTransformer(nn.Module):
    def __init__(self, vocab_size=100, emb_dim=64, nhead=4, num_layers=2):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, emb_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=nhead,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.classifier = nn.Linear(emb_dim, 3)

    def forward(self, x):
        x = self.embedding(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)
