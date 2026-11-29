import torch
import numpy as np

# Load token IDs
tokens = np.load("data/token_ids.npy")

print("Total tokens:", len(tokens))

# Number of tokens the model sees at once
block_size = 128

# Create input and target sequences
inputs = []
targets = []

for i in range(0, len(tokens) - block_size, block_size):

    x = tokens[i:i + block_size]
    y = tokens[i + 1:i + block_size + 1]

    inputs.append(x)
    targets.append(y)

# Convert to PyTorch tensors
inputs = torch.tensor(np.array(inputs), dtype=torch.long)
targets = torch.tensor(np.array(targets), dtype=torch.long)

print("Input shape:", inputs.shape)
print("Target shape:", targets.shape)

# Save
torch.save(
    {
        "inputs": inputs,
        "targets": targets
    },
    "data/training_data.pt"
)

print("Training dataset created!")
print("Saved to: data/training_data.pt")