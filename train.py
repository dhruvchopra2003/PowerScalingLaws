from dataset import WikiTextDataset

dataset = WikiTextDataset(split="train", seq_len=128)

print(f"vocab size: {len(dataset.vocab)}")
print(f"dataset size: {len(dataset)}")