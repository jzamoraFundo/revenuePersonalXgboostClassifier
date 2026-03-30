# src/data/cleaner.py
from .textCleaner import TextCleaner
from pathlib import Path
import yaml

def _run_text_cleaner(config_path):
    """Encapsulate the cleaning process"""
    # load config
    with open(config_path, 'r' ) as file:
        config = yaml.safe_load(file)

    # Instace the class and load the data
    tx_data = TextCleaner(config['raw_dataset'])

    # run the pipeline
    tx_data.run_pipeline(config['pipeline'])


def cleaner(text_clean_path):
    return_path = _run_text_cleaner(text_clean_path)


if __name__ == "__main__":
    ROOT = Path.cwd().parent
    text_cleaner_config_path = 'configs/cleaner.yaml'
    cleaner(text_cleaner_config_path)
    