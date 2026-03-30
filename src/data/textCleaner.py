# src/data/textCleaner.py
import pandas as pd
import numpy as np
import json
import re
from pathlib import Path
import time
import yaml


class TextCleaner:
    def __init__(self, path, create_columns = 0):
        try:
            self.transactions = pd.read_parquet(path, engine = 'pyarrow')
            self.metadata = None
            self.create_columns = create_columns
        except Exception as e:
            print(f"There was an error loading the file {path}: {e}")
            self.transactions = None

    def _get_target_column(self, column):
        """helper for create a new column in the dataset or replace in tthe current one."""
        return column + "_new" if self.create_columns == 1 else column

    # =========================================================
    # Clean a text through regex expressions
    # =========================================================
    def _load_compile_cleaning_patterns(self,path):
        """helper to compile the regex patterns."""
        config_path = Path(path)
        with config_path.open('r', encoding='utf-8') as file:
            config = json.load(file)      
        return {name: re.compile(pattern) for name, pattern in config.items()}
    
    def clean_regex(self,path,columns):
        """Clean the columns through regular expressions"""
        patterns = self._load_compile_cleaning_patterns(path)
        
        for column in columns:
            target = self._get_target_column(column)
            self.transactions[target] = self.transactions[column].str.lower()
            for name, regex in patterns.items():
                self.transactions[target] = self.transactions[target].str.replace(regex, ' ', regex=True)
            self.transactions[target] = self.transactions[target].str.strip()

    # =========================================================
    # Clean geography
    # =========================================================
    def _load_compile_geography(self,path):
        """helper to compile the geography dictionary."""
        all_cities = []
        all_states = []
        config_path = Path(path)
        name = config_path.stem

        with config_path.open('r', encoding='utf-8') as file :
            geo_data = json.load(file)[name]
        
        for state_code, info in geo_data.items():
            all_cities.extend(info.get('cities',[]))
            all_states.append(info.get('name',''))     

        city_patterns = [re.escape(city) for city in all_cities]
        state_patterns = [re.escape(state) for state in all_states]
        geo_patterns = city_patterns + state_patterns
        return re.compile(r"\b(?:{})\b".format("|".join(geo_patterns)), re.IGNORECASE)
       
    def clean_geography(self,path,columns):
        """Clean the geography terms in the text columns through the compiled dictionary."""
        geo_regex = self._load_compile_geography(path)
        
        for column in columns:
            target = self._get_target_column(column)
            self.transactions[target] = (
                self.transactions[target]
                .str.replace(geo_regex, ' ', regex=True)
                .str.replace(r"\s+", ' ', regex=True)   # For double spaces
                .str.strip()
            )
    # =========================================================
    # Remove words
    # =========================================================    
    def remove_words(self,path,columns):
        """Remove stopwords from a dictionary."""
        config_path = Path(path)
        name = config_path.stem

        with config_path.open('r', encoding='utf-8') as file:
            pattern_list = json.load(file)[name]
        raw_pattern = r'\b(?:' + '|'.join(map(re.escape,pattern_list)) + r')\b'
        pattern = re.compile(raw_pattern)

        for column in columns:
            target = self._get_target_column(column)
            self.transactions[target] = self.transactions[target].str.lower().replace(pattern,' ',regex=True)
    # =========================================================
    # Replace words
    # ========================================================= 
    def replace_words(self,path,columns):
        """Replace words from a dictionary."""
        config_path = Path(path)
        name = config_path.stem

        with config_path.open('r', encoding='utf-8') as file:
            raw_replacements = json.load(file)[name]
        
        replacements = {re.compile(k): v for k, v in raw_replacements.items()}
        for column in columns:
            target = self._get_target_column(column)
            self.transactions[target] = self.transactions[target] .replace(replacements, regex=True)
    # =========================================================
    # Replace words
    # =========================================================
    def save_cleaned_data(self,path,parquet_engine):
        """Clean the geography terms in the text columns through the compiled dictionary"""
        BASE_DIR = Path(__file__).resolve().parent.parent.parent
        #print(f'{BASE_DIR}')
        save_path = BASE_DIR / path
        #save_path.parent.mkdir(parents=True, exist_ok=True)
        
        if "Unnamed: 0" in self.transactions.columns:
            self.transactions = self.transactions.drop(columns=["Unnamed: 0"])
        
        self.transactions.to_parquet(save_path,engine=parquet_engine, index=False)
    # =========================================================
    # Run the pipeline
    # =========================================================
    def run_pipeline(self, pipeline):
        """Run the cleaning pipeline based in the cleaning configuration file"""
        start = time.time()
        for step in pipeline:
            method_start = time.time()
            method = getattr(self, step['method']) # find the function in the class
            method(*step['args']) #run the method
            print(f"... {step['method']} applied in {time.time()- method_start:.2f} sec ...")
        print(f"... Cleaning process complete in {time.time()- start:.2f} sec ...")
    # =========================================================
    #  Run the text cleaner process
    # =========================================================    
    def run_text_cleaner(config_path):
        """Encapsulates the text cleaning pipeline logic"""
        # load config
        with open(config_path, 'r' ) as file:
            config = yaml.safe_load(file)
        # Instace the class and load the data
        tx_data = TextCleaner(config['raw_dataset'])
        # run the pipeline
        tx_data.run_pipeline(config['pipeline'])
        return config["save_data_path"]


if __name__ == '__main__':

    # load config
    with open('config/cleaner_config.yaml', 'r' ) as file:
        config = yaml.safe_load(file)
    
    # Instace the class and load the data
    tx_data = TextCleaner(config['raw_dataset'])

    # run the pipeline
    tx_data.run_pipeline(config['pipeline'])

    print(tx_data.transactions['transaction_description'].head())


    


    

