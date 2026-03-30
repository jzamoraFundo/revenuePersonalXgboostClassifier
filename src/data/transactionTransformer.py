# src/data/transactionTransformer.py
import pandas as pd
import numpy as np
import json
import re
from pathlib import Path
from rapidfuzz import process, fuzz
import spacy
import time
import yaml
import polars as pl
import gc

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier


class TransactionTransformer:
    def __init__(self, path, nlp_model='en_core_web_lg'):
        try:
            self.transactions = pd.read_parquet(path, engine = 'pyarrow')
            self.metadata = None
            self.nlp = spacy.load(nlp_model, disable=['parser']) if nlp_model else None
        except Exception as e:
            print(f"There was an error loading the file {path}: {e}")
            self.transactions = None
    # =========================================================
    # Extract metadata and features
    # =========================================================
    def extract_metadata(self,metadata_cols):
        """Divide data in metadata and features."""
        try:
            self.metadata = self.transactions[metadata_cols]
            self.transactions = self.transactions.drop(columns = metadata_cols)
        except Exception as e:
            print(f'There is an error deleting the metadata columns from the transactions dataframe... {e}')
            return None
    # =========================================================
    # Group categories with low frequencies
    # =========================================================
    def group_transactions_by_frequence(self, columns_to_group):
        """Find the categories with low frequency and creates a big catergory that group them."""
        try:
            for column_name, parameters in columns_to_group.items(): 
                threshold, replacement = parameters.values()
                frequency = self.transactions[column_name].value_counts()
                low_frequencies = frequency[frequency < threshold].index
                self.transactions[column_name + '_grouped'] = (
                    self.transactions[column_name].replace(low_frequencies, replacement)
                )
        except Exception as e:
            print(f'There is an error creating the groups... {e}')
    # =========================================================
    # Replace values in a column
    # =========================================================
    def columns_manual_replacement(self,columns,replacements):
        """Replace the values in a column with new values from a dictionary."""
        for column in columns:
            self.transactions[column] = self.transactions[column].replace(replacements)
    # =========================================================
    # Extract the transaction information as method or type from the transaction description
    # =========================================================
    def _build_extract_patterns(self,tx_method_dict):
     """Extract the patterns from a dictionary."""
     patterns = []
     for tx_method, keywords in tx_method_dict.items():
          simple_words = []
          regex_patterns = []
          #Classify each key as compare by word or regex
          for key in keywords:
               if "\\" in key or "(" in key or "|" in key or ".*" in key:
                    regex_patterns.append(f"(?:{key})") 
               else:
                    simple_words.append(re.escape(key))
          if simple_words:
               regex_patterns.append(r'\b(?:' + '|'.join(simple_words) + r')\b')
          if regex_patterns:
               pattern_str = '(?:' + '|'.join(regex_patterns) + ')'
               patterns.append(f'(?P<{tx_method}>{pattern_str})')
     return '|'.join(patterns)

    def _compile_extract(self,path):
        """Compile the extracted patterns."""
        config_path = Path(path)
        name = config_path.stem
        with config_path.open('r', encoding='utf-8') as file:
            dict_extracts = json.load(file)[name]
        raw_extracts = self._build_extract_patterns(dict_extracts)
        return name,  re.compile(raw_extracts, re.IGNORECASE) 

    def extract_transaction_information(self,path_list,column):
        """Create a new column with the extracted info about the transaction."""
        for path in path_list:
            new_column,pattern = self._compile_extract(path)
            # Extract all the coincidences
            matches = self.transactions[column].str.extract(pattern)
            matches_notna = matches.notna()
            no_match = ~matches_notna.any(axis=1)
            self.transactions[new_column] = matches_notna.idxmax(axis=1)
            self.transactions[new_column] = self.transactions[new_column].mask(no_match,None)
            self.transactions[column] = (
                self.transactions[column]
                .str.replace(pattern, ' ', regex=True)
                .str.replace(r'\s+', ' ', regex=True)
                .str.strip()
            )
    # =========================================================
    # Extract the highrisk entities from the transaction description
    # =========================================================
    def extract_highrisk_entities(self,path,column):
        """Extract the highrisk entities."""
        config_path = Path(path)
        name = config_path.stem
        with config_path.open('r',encoding='utf-8') as file:
            high_risk_entities = json.load(file)[name]
        all_merchants = []
        merchant_to_category = {}

        for category, merchants in high_risk_entities.items():
            for merchant in merchants:
                all_merchants.append(merchant)
                merchant_to_category[merchant] = category
        
        matches = process.cdist(
        self.transactions[column],
        all_merchants,
        scorer=fuzz.partial_ratio,
        score_cutoff=80,
        workers=4
        )

        best_match_idx = matches.argmax(axis = 1)
        best_score = matches.max(axis=1)
        self.transactions[column] = [ all_merchants[i] if score>=80 else original for i, score,original in zip(best_match_idx, best_score,self.transactions[column])]
    # =========================================================
    # Extract others entities that can be identified in the transaction description
    # =========================================================
    def _extract_main_entity(self,doc):
        for ent in doc.ents:
            if ent.label_ == 'ORG':
                return ent.text
        return None

    def extract_others_entities(self,column):
        """Extract entities through spacy."""
        texts = self.transactions[column].tolist()
        # batch processing with nlp.pipe
        self.transactions['tmp_extract_result'] = [ 
            self._extract_main_entity(doc)
            for doc in self.nlp.pipe(texts, batch_size=5000, n_process=4)
        ]

        self.transactions[column] = self.transactions['tmp_extract_result'].combine_first(self.transactions[column])
        self.transactions = self.transactions.drop(columns=['tmp_extract_result'])
    # =========================================================
    #  Create new date features
    # =========================================================
    def create_date_features(self, date_column, features, drop_original=True):
        """Decompose the date to create new features."""
        self.transactions[date_column] = pd.to_datetime(self.transactions[date_column], utc=True, errors='coerce')

        if "month" in features:
            self.transactions["tx_month"] = self.transactions[date_column].dt.month
        if "day" in features:
            self.transactions["tx_day"] = self.transactions[date_column].dt.day
        if "week_day" in features:
            self.transactions["tx_week_day"] = self.transactions[date_column].dt.dayofweek
        if "week_year" in features:
            self.transactions["tx_week_year"] = self.transactions[date_column].dt.isocalendar().week
        if "week_month" in features:
            self.transactions["tx_week_month"] = (self.transactions[date_column].dt.day - 1) // 7 + 1
        if "is_weekend" in features:
            self.transactions["tx_is_weekend"] = self.transactions[date_column].dt.dayofweek.isin([5, 6]).astype(int)

        if drop_original:
            self.transactions = self.transactions.drop(columns=[date_column], errors="ignore")

    # =========================================================
    # Create a column to categorize transactions recurrence.
    # =========================================================
    def create_recurrent_levels(self,group_columns,temp_column,grouping,choices,new_column):
        """Count the times that a transaction happened and make a category."""
        # Count tx by group
        self.transactions[temp_column] = self.transactions.groupby(group_columns)[grouping].transform("count")
        # Define conditions and values
        conditions = [
            self.transactions[temp_column] <= 1,
            self.transactions[temp_column] <= 5,
            self.transactions[temp_column] <= 10,
        ]

        # Create column with np.select
        self.transactions[new_column] = np.select(
            conditions,
            choices,
            default="high_recurrent"
        )
    # =========================================================
    # Fill the empty spaces in the dataframe
    # =========================================================
    def fill_na(self,string_features,numeric_features):
        """Fill empty or nan values."""
        for feature in string_features:
            self.transactions[feature] = self.transactions[feature].fillna("unknown")
        
        for feature in numeric_features:
            self.transactions[feature] = self.transactions[feature].fillna(0)
    # =========================================================
    # Transform some date features in sin and cos to make them cyclical 
    # =========================================================
    def transform_in_cyclic(self,cyclic_columns):
        """Create new features from date to avoid hierarchical dates evaluation."""
        for column in cyclic_columns:
            if column == 'month':
                self.transactions[f'tx_{column}_sin'] = np.sin(2 * np.pi * self.transactions[f'tx_{column}']/12)
                self.transactions[f'tx_{column}_cos'] = np.cos(2 * np.pi * self.transactions[f'tx_{column}']/12)
            elif column == 'day':
                self.transactions[f'tx_{column}_sin'] = np.sin(2 * np.pi * self.transactions[f'tx_{column}']/31)
                self.transactions[f'tx_{column}_cos'] = np.cos(2 * np.pi * self.transactions[f'tx_{column}']/31)
            elif column == 'week_day': 
                self.transactions[f'tx_{column}_sin'] = np.sin(2 * np.pi * self.transactions[f'tx_{column}']/7)
                self.transactions[f'tx_{column}_cos'] = np.cos(2 * np.pi * self.transactions[f'tx_{column}']/7)
    # =========================================================
    # Transform some date features tanh to make them in a -1,1 range
    # =========================================================
    def transform_in_tanh(self, cyclic_columns):
        """Other alternative to transform date features this time transform it in values from -1 to 1."""
        max_values = {
            'month': 12,
            'day': 31,
            'week_day': 7
        }
        for column in cyclic_columns:
            if column in max_values:
                # scale to keep proprotionality
                scaled = 2 * np.pi * self.transactions[f'tx_{column}'] / max_values[column]
                # Apply tanh
                self.transactions[f'tx_{column}_tanh'] = np.tanh(scaled)
    # =========================================================
    # Delete unnecesary columns to free memory
    # =========================================================    
    def drop_unnecesary_columns(self,columns_list):
        """Delete columns to free memory."""
        self.transactions = self.transactions.drop(columns_list, axis= 1)
    # =========================================================
    # Calculate the amount_category feature
    # =========================================================
    def create_categories_with_decision_tree(self,x_column,y_column,column_name):
        """Become amount in a category through a decision tree."""
        #Defining X and y for the classifier
        X = self.transactions[x_column].values.reshape(-1, 1)
        y = self.transactions[y_column]  # Target variable

        #Training the decisionTree
        tree = DecisionTreeClassifier(
            max_leaf_nodes=40,
            min_samples_leaf=1000,
            random_state=42,
            max_depth=5,
        )
        tree.fit(X, y)

        #ordering the thresholds
        thresholds = sorted(tree.tree_.threshold[tree.tree_.threshold != -2])
        bins = [-np.inf] + thresholds + [np.inf]
        self.transactions[column_name] = pd.cut(self.transactions[x_column], bins=bins).astype(str) #<- convert, if not will be bin type.
    # =========================================================
    # Use the keywords related to the transactions to create categories attached.
    # =========================================================
    def add_keywords_groups(self, keywords_path, tx_keywords_path):
        """Calculate new features realted to the keywords."""

        # Extract transaction IDs
        transactions_ids = self.transactions["transaction_id"].tolist()
        
        # Load and filter keywords
        transactions_keywords_df = pd.read_csv(tx_keywords_path, encoding="utf-8")

        # Filtering by relevant transactions
        transactions_keywords_df = transactions_keywords_df[
            transactions_keywords_df["Id"].isin(transactions_ids)
        ]

        # clean keywords
        transactions_keywords_df["Keywords"] = (
            transactions_keywords_df["Keywords"]
            .fillna("")
            .str.lower()
            .str.strip()
        )
        
        # Create features with TF-IDF + SVD
        # TF-IDF: Convert text in a numerical matrix
        vectorizer = TfidfVectorizer(
            max_features=600,        # Top 1000 relevant words
            min_df=2,                 # Ignore 1 time words
            max_df=0.8,               # Ignore common words (>80%)
            ngram_range=(1, 1),       # Using n-grams with 1 word and 2 words
            strip_accents='unicode',
            lowercase=True
        )
        
        X_tfidf = vectorizer.fit_transform(transactions_keywords_df["Keywords"])
        # SVD: Dimensional reduction
        N_COMPONENTS = 50  # Can be adjusted (30-100 is a good range)

        svd = TruncatedSVD(
            n_components=N_COMPONENTS,
            n_iter=7,           # More iterations = more accurate
            random_state=42
        )
        X_reduced = svd.fit_transform(X_tfidf)
        
        # Explained variance
        #explained_var = svd.explained_variance_ratio_.sum() * 100
        #print(f"... Explained variance: {explained_var:.2f}%")#<- for check
        
        # Cleaning memory
        del X_tfidf
        gc.collect()
        
        # Create dataframe with the new features
        features_df = pd.DataFrame(
            X_reduced,
            columns=[f"group_{i+1}" for i in range(N_COMPONENTS)]
        )
        # Add id column to merge
        features_df["Id"] = transactions_keywords_df["Id"].values
        
        # Cleaning memory
        del X_reduced, transactions_keywords_df
        gc.collect()
        
        # Merge new features with current transaction features
        self.transactions = self.transactions.merge(
            features_df,
            left_on='transaction_id',
            right_on='Id',
            how='left',
            suffixes=('', '_drop')
        )
        
        # Cleaning duplicates columns
        self.transactions = self.transactions.drop(columns=['Id'], errors='ignore')
        
        drop_cols = [col for col in self.transactions.columns if col.endswith('_drop')]
        if drop_cols:
            self.transactions = self.transactions.drop(columns=drop_cols)
        
        # Filling with nan or 0 columns without keywords
        group_cols = [f"group_{i+1}" for i in range(N_COMPONENTS)]
        self.transactions[group_cols] = self.transactions[group_cols].fillna(0)

        # Saving vectorizer and svd
        self.keyword_vectorizer = vectorizer
        self.keyword_svd = svd
        
    # =========================================================
    # Save data for train
    # =========================================================
    def save_transformed_data(self,path,parquet_engine):
        """Save data for train in parquets."""
        self.transactions.to_parquet(path[0],engine=parquet_engine, index=False)
        self.metadata.to_parquet(path[1],engine=parquet_engine, index=False)
    # =========================================================
    # Create new columns through a separator
    # =========================================================
    def split_column(self,columns,separator=","):
        """Split a column in two from a separator (default=,)."""
        split_cols = self.transactions[columns[0]].str.split(",", n=1, expand=True)
        self.transactions[columns[0]] = np.where(split_cols[0].notna(), split_cols[0].str.strip(), "unknown")
        self.transactions[columns[1]] = np.where(split_cols[1].notna(), split_cols[1].str.strip(), "unknown")
    # =========================================================
    # Group the risk columns in one new risk category
    # =========================================================
    def group_risk(self,old_values,new_value,column):
        self.transactions[column] = self.transactions[column].replace(old_values, new_value)
    # =========================================================
    # Create amount-based features for model training
    # =========================================================
    def create_amount_features(self, amount_column='transaction_amount', account_column='account_id'):
        """
        Create derived features from transaction amount:
        - transaction_amount_log: Log transformation for scale normalization
        - amount_abs: Absolute value (handles negative amounts)
        - amount_percentile_account: Percentile rank within each account
        
        Args:
            amount_column: Name of the amount column (default: 'transaction_amount')
            account_column: Name of the account ID column (default: 'account_id')
        """
        try:
            # 1. Log transformation (handles negative values with abs)
            self.transactions['transaction_amount_log'] = np.log1p(
                np.abs(self.transactions[amount_column])
            )
            
            # 2. Absolute value
            self.transactions['amount_abs'] = np.abs(
                self.transactions[amount_column]
            )
            
            # 3. Percentile within account
            self.transactions['amount_percentile_account'] = (
                self.transactions.groupby(account_column)[amount_column]
                .rank(pct=True)
                .fillna(0.5)  # Fill NaN with median percentile
            )
            
            print(f"Created amount features")
            
        except Exception as e:
            print(f'There was an error creating amount features: {e}')
            raise
    # =========================================================
    # Run the pipeline
    # =========================================================
    def run_pipeline(self, pipeline):
        """Run the data transformation pipeline based in the transformer configuration file"""
        start = time.time()
        for step in pipeline:
            method_start = time.time()
            method = getattr(self, step['method']) # find the function in the class
            method(*step['args']) #run the method
            print(f"... {step['method']} applied in {time.time()- method_start:.2f} sec ...")
        print(f"... Transforming process complete in {time.time()- start:.2f} sec ...")
    # =========================================================
    # Run the transactions transformer process
    # =========================================================
    def run_transaction_transformer():
        # load config
        with open('config/transformations_config.yaml', 'r' ) as file:
            config = yaml.safe_load(file)

        # Instance the class and load the data
        tx_data = TransactionTransformer(config['clean_dataset'])

        print(f' columnas del cleaner que me sirven: {tx_data.transactions.columns}')
        # run the pipeline
        tx_data.run_pipeline(config['pipeline'])
        return config['clean_transformed_data_path'], config['metadata_path']

if __name__ == '__main__':

    # load config
    with open('config/transformations_config.yaml', 'r' ) as file:
        config = yaml.safe_load(file)
    
    # Instace the class and load the data
    tx_data = TransactionTransformer(config['clean_dataset'])
    # run the pipeline
    tx_data.run_pipeline(config['pipeline'])
    print(tx_data.transactions['transaction_description'].head())
    

    

