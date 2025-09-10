
import torch
import torch.nn as nn
import torch.optim as optim
from model import BriLLM
from tokenizer import SimpleTokenizer

def load_data_and_tokenize(filepath, tokenizer):
    raw_sentences = []
    with open(filepath, 'r') as f:
        for line in f:
            raw_sentences.append(line.strip())
    
    tokenizer.fit_on_texts(raw_sentences)
    
    tokenized_data = []
    for sentence in raw_sentences:
        tokens = tokenizer.texts_to_sequences([sentence])[0]
        if len(tokens) > 1:
            input_sequence = tokens[:-1]
            target_token = tokens[-1]
            tokenized_data.append((input_sequence, target_token))
    return tokenized_data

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
    # Initialize tokenizer
    tokenizer = SimpleTokenizer()

    # Load and tokenize data from file
    test_data_path = "../data/test_data.txt"
    dummy_data = load_data_and_tokenize(test_data_path, tokenizer)

    vocab_size = tokenizer.vocab_size
    node_dim = 32
    num_nodes = vocab_size
    sequence_prediction_capacity = 32

    model = BriLLM(vocab_size, node_dim, num_nodes, sequence_prediction_capacity)

    print("Starting training...")
    train_model(model, dummy_data, epochs=5)

    # Save the trained model and tokenizer vocabulary
    torch.save(model.state_dict(), "brillm_model.pth")
    with open("tokenizer_vocab.txt", "w") as f:
        for word in tokenizer.id_to_word:
            f.write(word + "\n")
    print("Model and tokenizer vocabulary saved.")


