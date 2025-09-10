
import torch
from model import BriLLM
from tokenizer import SimpleTokenizer

def load_model(model_path, vocab_size, node_dim, num_nodes, sequence_prediction_capacity):
    model = BriLLM(vocab_size, node_dim, num_nodes, sequence_prediction_capacity)
    model.load_state_dict(torch.load(model_path))
    model.eval() # Set the model to evaluation mode
    return model

def load_tokenizer_vocab(vocab_filepath):
    with open(vocab_filepath, "r") as f:
        vocab = [line.strip() for line in f]
    return SimpleTokenizer(vocab=vocab)

def generate_text(model, tokenizer, input_text, num_generations=5):
    input_sequence = tokenizer.texts_to_sequences([input_text])[0]
    generated_sequence = list(input_sequence)
    
    for _ in range(num_generations):
        with torch.no_grad(): # No gradient calculation during inference
            logits = model(generated_sequence)
            # Get the predicted token ID from the logits
            predicted_token_id = torch.argmax(logits).item()
            generated_sequence.append(predicted_token_id)
            
    return tokenizer.sequences_to_texts([generated_sequence])[0]

# Example Usage (for testing purposes)
if __name__ == '__main__':
    vocab_size = 100 # This should ideally be loaded from the tokenizer_vocab.txt or a config
    node_dim = 32
    num_nodes = vocab_size
    sequence_prediction_capacity = 32
    model_path = "brillm_model.pth"
    tokenizer_vocab_path = "tokenizer_vocab.txt"

    try:
        tokenizer = load_tokenizer_vocab(tokenizer_vocab_path)
        vocab_size = tokenizer.vocab_size # Update vocab_size based on loaded tokenizer
        model = load_model(model_path, vocab_size, node_dim, num_nodes, sequence_prediction_capacity)
        print("Model and tokenizer loaded successfully.")

        # Example inference with text input
        input_text = "hello world"
        print(f"Input text: [1m{input_text}[0m")
        generated_text = generate_text(model, tokenizer, input_text, num_generations=5)
        print(f"Generated text: [1m{generated_text}[0m")

        input_text_2 = "world is"
        print(f"\nInput text: [1m{input_text_2}[0m")
        generated_text_2 = generate_text(model, tokenizer, input_text_2, num_generations=3)
        print(f"Generated text: [1m{generated_text_2}[0m")

    except FileNotFoundError:
        print(f"Error: Model file ({model_path}) or tokenizer vocabulary file ({tokenizer_vocab_path}) not found. Please run train.py first to train and save the model and tokenizer.")
    except Exception as e:
        print(f"An error occurred: {e}")


