from typing import List, Dict

class SimpleTokenizer:
    """
    A word-level tokenizer with special tokens.
    """
    
    def __init__(self):
        self.word_to_id: Dict[str, int] = {}
        self.id_to_word: Dict[int, str] = {}
        self.vocab_size = 0
        
        # Special tokens
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
    
    def build_vocab(self, texts: List[str]) -> None:
        """
        Build vocabulary from a list of texts.
        Add special tokens first, then unique words.
        """
        texts = " ".join(texts)
        words = texts.lower().split()
        unique_words = []
        seen = set()
        for word in words:
            if word not in seen:
                unique_words.append(word)
                seen.add(word)
        for count, token in enumerate([self.pad_token, self.unk_token, self.bos_token, self.eos_token] + sorted(unique_words)):
            self.word_to_id[token] = count
            self.id_to_word[count] = token
        self.vocab_size = len(self.word_to_id)
    
    def encode(self, text: str) -> List[int]:
        """
        Convert text to list of token IDs.
        Use UNK for unknown words.
        """
        encoded = []
        text = text.lower().split()
        for tex in text:
            if tex not in self.word_to_id:
                encoded.append(self.word_to_id[self.unk_token])
            else:
                encoded.append(self.word_to_id[tex])
        return encoded
    
    def decode(self, ids: List[int]) -> str:
        """
        Convert list of token IDs back to text.
        """
        decoded = []
        for token_id in ids:
            if token_id not in self.id_to_word:
                decoded.append(self.id_to_word[1])
            else:
                decoded.append(self.id_to_word.get(token_id))
        return " ".join(decoded)
