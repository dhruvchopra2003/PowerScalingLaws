import torch
from torch.utils.data import Dataset
import torchtext

torchtext.disable_torchtext_deprecation_warning()
from torchtext.datasets import WikiText2
from torchtext.data.utils import get_tokenizer
from collections import Counter
from torchtext.vocab import vocab


class WikiTextDataset(Dataset):
    def __init__(self, split="train", seq_len=128, min_freq=2):
        self.seq_len = seq_len
        tokenizer = get_tokenizer("basic_english")

        raw_text_iter = WikiText2(split=split)

        counter = Counter()
        tokens = []

        for line in raw_text_iter:
            line_tokens = tokenizer(line)
            tokens.extend(line_tokens)
            counter.update(line_tokens)

        self.vocab = vocab(counter, min_freq=min_freq)
        self.vocab.set_default_index(self.vocab["<unk>"])

        self.data = torch.tensor(
            [self.vocab[token] for token in tokens],
            dtype=torch.long
        )

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + 1:idx + self.seq_len + 1]
        return x, y