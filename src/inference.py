
import torch
from model import BriLLM

def load_data(filepath):
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            tokens = list(map(int, line.strip().split()))
            if len(tokens) > 0:
                data.append(tokens)
    return data

def load_model(model_path, vocab_size, node_dim, num_nodes, sequence_prediction_capacity):
    model = BriLLM(vocab_size, node_dim, num_nodes, sequence_prediction_capacity)
    model.load_state_dict(torch.load(model_path))
    model.eval() # Set the model to evaluation mode
    return model

def generate_text(model, input_sequence, num_generations=5):
    generated_sequence = list(input_sequence)
    for _ in range(num_generations):
        with torch.no_grad(): # No gradient calculation during inference
            logits = model(generated_sequence)
            # Get the predicted token ID from the logits
            predicted_token_id = torch.argmax(logits).item()
            generated_sequence.append(predicted_token_id)
    return generated_sequence

# Example Usage (for testing purposes)
if __name__ == '__main__':
    vocab_size = 100
    node_dim = 32
    num_nodes = vocab_size
    sequence_prediction_capacity = 32
    model_path = "brillm_model.pth"

    try:
        model = load_model(model_path, vocab_size, node_dim, num_nodes, sequence_prediction_capacity)
        print("Model loaded successfully.")

        # Load data from file for inference
        test_data_path = "../data/test_data.txt"
        test_sequences = load_data(test_data_path)

        for i, input_tokens in enumerate(test_sequences):
            print(f"\n--- Test Sequence {i+1} ---")
            print(f"Input sequence: {input_tokens}")
            generated_tokens = generate_text(model, input_tokens, num_generations=5)
            print(f"Generated sequence: {generated_tokens}")

    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}. Please run train.py first to train and save the model.")
    except Exception as e:
        print(f"An error occurred: {e}")


