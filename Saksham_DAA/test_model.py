import torch
from model import SakshamDAA

# Model settings
vocab_size = 16932

# Load training data
dataset = torch.load(
    "data/training_data.pt",
    weights_only=True
)

inputs = dataset["inputs"]
targets = dataset["targets"]

print("Input shape:", inputs.shape)
print("Target shape:", targets.shape)

# Create model
model = SakshamDAA(vocab_size)

print("\nModel created successfully!")

# Take first training example
x = inputs[:2]
y = targets[:2]

# Run model
logits, loss = model(x, y)

print("Input to model:", x.shape)
print("Model output:", logits.shape)
print("Initial loss:", loss.item())

print("\nTest successful!")