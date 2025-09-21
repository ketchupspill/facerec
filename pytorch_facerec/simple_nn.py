import torch
import torch.nn as nn
import torch.optim as optim

# Define a simple feedforward neural network
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(2, 4)  # input: 2 features -> hidden: 4 neurons
        self.fc2 = nn.Linear(4, 1)  # output: 1 value

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Create the model
model = SimpleNN()
print(model)

inputs = torch.tensor([[0.0, 0.0],
                       [0.0, 1.0],
                       [1.0, 0.0],
                       [1.0, 1.0]])
targets = torch.tensor([[0.0],
                        [1.0],
                        [1.0],
                        [0.0]])

# Loss function & optimizer
loss_fn = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# Training loop
for epoch in range(100):
    optimizer.zero_grad()           # reset gradients
    outputs = model(inputs)         # forward pass
    loss = loss_fn(outputs, targets)
    loss.backward()                 # backward pass
    optimizer.step()                # update weights
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
