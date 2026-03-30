# src/data/transformer.py
from .transactionTransformer import TransactionTransformer
from pathlib import Path
import yaml

def _run_transaction_transformer(config_path):
    # load config
    with open(config_path, 'r' ) as file:
        config = yaml.safe_load(file)

    # Instance the class and load the data
    tx_data = TransactionTransformer(config['clean_dataset'])
    
    # run the pipeline
    tx_data.run_pipeline(config['pipeline'])
    

#def main(text_clean_path,transaction_transform_path,train_config_path):
def transformer(text_clean_path):
    _run_transaction_transformer(text_clean_path)


if __name__ == "__main__":
    ROOT = Path.cwd().parent
    text_transformer_config_path = 'configs/transformer.yaml'

    transformer(text_transformer_config_path)
    