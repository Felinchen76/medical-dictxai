"""Train the BloodMNIST classifier and save a checkpoint."""

import torch
import torch.nn as nn
import torch.optim as optim
from src.dictxai.model import BloodMNISTClassifier

def train_model(train_loader, num_epochs=10, learning_rate=0.001, checkpoint_path="checkpoint.pth"):
    model = BloodMNISTClassifier()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), checkpoint_path)