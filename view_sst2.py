from datasets import load_dataset

dataset = load_dataset("nyu-mll/glue", "sst2", split="train")
print(f"Total examples: {len(dataset)}\n")

for i in range(10):
    row = dataset[i]
    label = "Positive" if row['label'] == 1 else "Negative"
    print(f"[{label}]  {row['sentence']}")
