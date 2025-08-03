import os
import torch
from config import TrainingConfig
from model_setup import ModelSetup
from data_processor import DataProcessor
from trainer import CustomTrainer

def main():
    config = TrainingConfig()
    
    print("Setting up model and tokenizer...")
    model_setup = ModelSetup(config)
    model, tokenizer = model_setup.setup_model_and_tokenizer()
    
    print("Setting up data processor...")
    data_processor = DataProcessor(tokenizer)
    
    print("Loading training data...")
    try:
        dataset = data_processor.load_data_from_json("training_data.json")
    except FileNotFoundError:
        print("No training data found, using sample data...")
        dataset = data_processor.create_sample_data()
    
    print("Preparing datasets...")
    train_dataset, eval_dataset = data_processor.prepare_dataset(dataset)
    
    print(f"Training dataset size: {len(train_dataset)}")
    print(f"Evaluation dataset size: {len(eval_dataset)}")
    
    print("Setting up trainer...")
    trainer = CustomTrainer(config, model, tokenizer, train_dataset, eval_dataset)
    
    print("Starting training...")
    trainer.train()
    
    print("Training completed!")
    print(f"Model saved to: {config.output_dir}")

if __name__ == "__main__":
    main() 