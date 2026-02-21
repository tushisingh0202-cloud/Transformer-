# models/train.py
import torch
from transformer_model import ETBERTInspiredTransformer

X, y = torch.load("results/train_data.pt")

model = ETBERTInspiredTransformer()
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(15):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

torch.save(model.state_dict(), "results/model.pth")
print("Model trained and saved.")
