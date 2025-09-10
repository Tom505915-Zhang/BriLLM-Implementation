
class SimpleTokenizer:
    def __init__(self, vocab=None):
        if vocab is None:
            self.word_to_id = {}
            self.id_to_word = []
        else:
            self.word_to_id = {word: i for i, word in enumerate(vocab)}
            self.id_to_word = list(vocab)

    def fit_on_texts(self, texts):
        for text in texts:
            for word in text.split():
                if word not in self.word_to_id:
                    self.word_to_id[word] = len(self.id_to_word)
                    self.id_to_word.append(word)

    def texts_to_sequences(self, texts):
        sequences = []
        for text in texts:
            sequence = [self.word_to_id.get(word, 0) for word in text.split()] # 0 for unknown words
            sequences.append(sequence)
        return sequences

    def sequences_to_texts(self, sequences):
        texts = []
        for sequence in sequences:
            text = " ".join([self.id_to_word[id] for id in sequence if id < len(self.id_to_word)])
            texts.append(text)
        return texts

    @property
    def vocab_size(self):
        return len(self.id_to_word)

# Example Usage
if __name__ == '__main__':
    corpus = [
        "hello world",
        "world is beautiful",
        "hello there"
    ]

    tokenizer = SimpleTokenizer()
    tokenizer.fit_on_texts(corpus)

    print(f"Vocabulary: {tokenizer.word_to_id}")
    print(f"Vocab Size: {tokenizer.vocab_size}")

    sequences = tokenizer.texts_to_sequences(["hello world", "this is a test"])
    print(f"Sequences: {sequences}")

    texts = tokenizer.sequences_to_texts([[0, 1], [2, 3, 4]])
    print(f"Texts: {texts}")


