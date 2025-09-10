
import torch
import torch.nn as nn
import torch.optim as optim
from model import BriLLM

def load_data(filepath):
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            tokens = list(map(int, line.strip().split()))
            if len(tokens) > 1:
                input_sequence = tokens[:-1]
                target_token = tokens[-1]
                data.append((input_sequence, target_token))
    return data

# Simplified training function for demonstration
def train_model(model, data, epochs=10, learning_rate=0.01):
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss() # Simplified loss for token prediction

    for epoch in range(epochs):
        total_loss = 0
        for input_sequence, target_token in data:
            optimizer.zero_grad()
            
            # Model now returns logits for all possible next tokens
            logits = model(input_sequence)
            
            # Ensure target_token is a tensor and has the correct shape for CrossEntropyLoss
            # CrossEntropyLoss expects target to be a 1D tensor of class indices
            target_tensor = torch.tensor([target_token], dtype=torch.long)

            loss = criterion(logits.unsqueeze(0), target_tensor) # Add batch dimension to logits
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(data):.4f}")

    print("Training complete.")

# Example Usage (for testing purposes)
if __name__ == '__main__':
    vocab_size = 100
    node_dim = 32
    num_nodes = vocab_size
    sequence_prediction_capacity = 32

    model = BriLLM(vocab_size, node_dim, num_nodes, sequence_prediction_capacity)

    # Load data from file
    test_data_path = "../data/test_data.txt"
    dummy_data = load_data(test_data_path)

    print("Starting training...")
    train_model(model, dummy_data, epochs=5)

    # Save the trained model
    torch.save(model.state_dict(), "brillm_model.pth")
    print("Model saved to brillm_model.pth")


