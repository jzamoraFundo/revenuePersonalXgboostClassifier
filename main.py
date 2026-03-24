from src.data.cleaner import cleaner
from src.data.transformer import transformer
from src.models.train_model import train_model
from pathlib import Path

def main():
    print("Hello from transactions-classifier!")



if __name__ == "__main__":
    ROOT = Path.cwd().parent
    path = 'configs/cleaner.yaml'
    cleaner(path)
    print("Cleaning process finished succesful ... Starting data transformations ...")
    path = 'configs/transformer.yaml'
    transformer(path)
    print("Transform process finished succesful ... Staring model training ...")
    path = 'configs/train.yaml'
    train_model(path)
    
