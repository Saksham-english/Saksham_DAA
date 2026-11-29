import torch
from model import SakshamDAA

# -----------------------------
# Settings
# -----------------------------

vocab_size = 16932
batch_size = 32
learning_rate = 3e-4
epochs = 10

# -----------------------------
# Device
# -----------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

# -----------------------------
# Load dataset
# -----------------------------

dataset = torch.load(
    "data/training_data.pt",
    weights_only=True
)

inputs = dataset["inputs"]
targets = dataset["targets"]

print("Training examples:", len(inputs))

# -----------------------------
# Create model
# -----------------------------

model = SakshamDAA(vocab_size)
model = model.to(device)

# -----------------------------
# Optimizer
# -----------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

# -----------------------------
# Training
# -----------------------------

model.train()

for epoch in range(epochs):

    total_loss = 0

    for i in range(0, len(inputs), batch_size):

        x = inputs[i:i + batch_size].to(device)
        y = targets[i:i + batch_size].to(device)

        # Forward pass
        logits, loss = model(x, y)

        # Clear old gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        total_loss += loss.item()

        if i % (batch_size * 50) == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"| Step {i}/{len(inputs)} "
                f"| Loss: {loss.item():.4f}"
            )

    average_loss = total_loss / (len(inputs) // batch_size)

    print(
        f"\nEpoch {epoch + 1} completed "
        f"| Average Loss: {average_loss:.4f}\n"
    )

# -----------------------------
# Save trained model
# -----------------------------

torch.save(
    model.state_dict(),
    "saksham_daa_model.pth"
)

print("Training complete!")
print("Model saved as: saksham_daa_model.pth")