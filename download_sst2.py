from datasets import load_dataset


python view_sst2.py



print("Downloading GLUE SST-2...")
dataset = load_dataset("nyu-mll/glue", "sst2", split="train")
print(f"Done. Train examples: {len(dataset['train'])}, Validation: {len(dataset['validation'])}")