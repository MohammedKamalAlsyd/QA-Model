from datasets import load_dataset
from pathlib import Path
import json

DATA_DIR = Path("data/raw")

def download_qa_dataset(dataset_name: str = "squad") -> None:
    """
    Download a QA dataset (like SQuAD) and save locally.
    
    Args:
        dataset_name (str): Name of the dataset on Hugging Face (e.g., 'squad', 'squad_v2')
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading {dataset_name}...")
    
    dataset = load_dataset(dataset_name)

    for split, dset in dataset.items():
        file_path = DATA_DIR / f"{dataset_name}_{split}.json"
        # SQuAD structure is slightly nested. 
        # We convert to JSON lines for easy reading/processing later.
        dset.to_json(file_path, orient="records", lines=True)
        print(f"Saved {split} split to {file_path}")

        # Optional: Print a sample to verify structure
        if split == 'train':
            print(f"\n--- Sample from {split} ---")
            sample = dset[0]
            print(f"Context: {sample['context'][:100]}...")
            print(f"Question: {sample['question']}")
            print(f"Answer: {sample['answers']['text'][0]}")
            print("---------------------------\n")

if __name__ == "__main__":
    download_qa_dataset()