import json
import pandas as pd
from datasets import Dataset
from typing import List, Dict, Any

class DataProcessor:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.max_length = 2048
        
    def format_instruction(self, instruction: str, input_text: str = "", output: str = "") -> str:
        if input_text:
            return f"<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n{instruction}\n\n{input_text}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
        else:
            return f"<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
    
    def tokenize_function(self, examples):
        texts = []
        for instruction, input_text, output in zip(examples['instruction'], examples['input'], examples['output']):
            text = self.format_instruction(instruction, input_text, output)
            texts.append(text)
        
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors=None
        )
        
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized
    
    def load_data_from_json(self, file_path: str) -> Dataset:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        df = pd.DataFrame(data)
        dataset = Dataset.from_pandas(df)
        return dataset
    
    def load_data_from_csv(self, file_path: str) -> Dataset:
        df = pd.read_csv(file_path)
        dataset = Dataset.from_pandas(df)
        return dataset
    
    def create_sample_data(self) -> Dataset:
        sample_data = [
            {
                "instruction": "Write a Python function to calculate fibonacci numbers",
                "input": "",
                "output": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"
            },
            {
                "instruction": "Explain what is machine learning",
                "input": "",
                "output": "Machine learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed."
            },
            {
                "instruction": "Write a function to sort a list",
                "input": "numbers = [3, 1, 4, 1, 5, 9, 2, 6]",
                "output": "def sort_list(numbers):\n    return sorted(numbers)\n\nsorted_numbers = sort_list(numbers)"
            }
        ]
        
        df = pd.DataFrame(sample_data)
        dataset = Dataset.from_pandas(df)
        return dataset
    
    def prepare_dataset(self, dataset: Dataset, split_ratio: float = 0.9) -> tuple:
        tokenized_dataset = dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=dataset.column_names
        )
        
        total_size = len(tokenized_dataset)
        train_size = int(total_size * split_ratio)
        eval_size = total_size - train_size
        
        train_dataset = tokenized_dataset.select(range(train_size))
        eval_dataset = tokenized_dataset.select(range(train_size, total_size))
        
        return train_dataset, eval_dataset 