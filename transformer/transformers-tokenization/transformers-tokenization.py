class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        specials = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        for i, s in enumerate(specials):
            self.word_to_id[s] = self.vocab_size
            self.id_to_word[self.vocab_size] = s
            self.vocab_size += 1

        words = set()
        for text in texts:
            for t in text.split():
                words.add(t.lower())

        words = sorted(list(words))
        for w in words:
            if w not in self.word_to_id:
                self.word_to_id[w] = self.vocab_size
                self.id_to_word[self.vocab_size] = w
                self.vocab_size += 1

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        res = []
        for t in text.split():
            t = t.lower()
            if t in self.word_to_id:
                res.append(self.word_to_id[t])
            else:
                res.append(self.word_to_id[self.unk_token])
        return res

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        res = []
        for id in ids:
            if id in self.id_to_word:
                res.append(self.id_to_word[id])
            else:
                res.append(self.unk_token)
        return " ".join(res).strip()