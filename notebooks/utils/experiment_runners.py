"""
Experiment runner classes for toxicity prediction experiments.

This module contains classes for running classification and regression experiments
on molecular toxicity datasets.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, make_scorer
from tqdm.autonotebook import tqdm

from utils import (
    try_normalize,
    extract_features_from_smile,
    preprocess_reg_targets,
    get_stratification_column,
    my_cross_val,
    get_mean_scores
)


class RegressionExperimentRunner:
    """
    Class for running regression experiments on molecular toxicity data.
    
    This class handles the complete pipeline from data loading to model evaluation
    for regression tasks (predicting continuous toxicity values).
    """
    
    def __init__(self, path_to_data: str, n_splits: int, model, metrics: list):
        """
        Initialize the regression experiment runner.
        
        Args:
            path_to_data: Path to the CSV data file
            n_splits: Number of cross-validation folds
            model: Scikit-learn compatible model with fit/predict interface
            metrics: List of metric functions to evaluate (e.g., [rmse, mape])
        """
        self.data = pd.read_csv(path_to_data)
        self.model = model
        self.dataset = pd.DataFrame()
        self.stratification_column = np.array([])
        self.folderer = StratifiedKFold(
            n_splits=n_splits, 
            shuffle=True, 
            random_state=42
        )
        self.mean_scores = pd.DataFrame()
        self.metrics = metrics

    def preprocess_smiles(self):
        """
        Preprocess the SMILES column:
        - Normalize SMILES representations
        - Filter rows with invalid SMILES
        - Remove duplicate SMILES
        """
        self.data['norm_smile'] = self.data['smile'].apply(try_normalize)
        self.data = self.data[self.data['norm_smile'].notna()]
        self.data.drop_duplicates(['norm_smile'], inplace=True)
    
    def prepare_dataset(self):
        """
        Prepare the dataset for training:
        - Convert target values to mol/kg and apply log transformation
        - Extract molecular fingerprint features
        - Remove rows with missing features or targets
        - Create stratification column for cross-validation
        """
        # Convert targets to standardized units
        preprocessed_targets = preprocess_reg_targets(
            self.data['norm_smile'].values, 
            self.data['dose'].values
        )
        
        # Extract features from SMILES
        features = np.array([
            extract_features_from_smile(smile) 
            for smile in tqdm(self.data['norm_smile'].values)
        ])
        
        # Build dataset
        self.dataset['features'] = features.tolist()
        self.dataset['targets'] = preprocessed_targets
        
        # Remove rows with missing data
        self.dataset = self.dataset[self.dataset.notna().all(axis=1)]
        
        # Create stratification column
        self.stratification_column = get_stratification_column(
            self.dataset['targets'].values
        )
        
    def get_scores(self):
        """
        Return mean scores from cross-validation.
        
        Returns:
            pandas Series with mean value for each metric
        """
        return self.mean_scores

    def run_experiment(self):
        """
        Run the complete experiment pipeline:
        1. Preprocess SMILES
        2. Prepare dataset
        3. Run cross-validation with custom stratification
        4. Calculate mean scores
        """
        self.preprocess_smiles()
        self.prepare_dataset()
        
        self.model, scores = my_cross_val(
            self.model, 
            self.dataset, 
            self.folderer, 
            self.metrics, 
            self.stratification_column
        )
        
        self.mean_scores = get_mean_scores(scores)


class ClassificationExperimentRunner:
    """
    Class for running classification experiments on molecular toxicity data.
    
    This class handles the complete pipeline from data loading to model evaluation
    for classification tasks (predicting binary or categorical toxicity labels).
    """
    
    def __init__(self, path_to_data: str, n_splits: int, model):
        """
        Initialize the classification experiment runner.
        
        Args:
            path_to_data: Path to the CSV data file
            n_splits: Number of cross-validation folds
            model: Scikit-learn compatible classification model
        """
        self.data = pd.read_csv(path_to_data)
        self.model = model
        self.dataset = pd.DataFrame()
        self.n_splits = n_splits
        
    def preprocess_smiles(self):
        """
        Preprocess the SMILES column:
        - Normalize SMILES representations
        - Filter rows with invalid SMILES
        - Remove duplicate SMILES
        """
        self.data['norm_smile'] = self.data['smile'].apply(try_normalize)
        self.data = self.data[self.data['norm_smile'].notna()]
        self.data.drop_duplicates(['norm_smile'], inplace=True)
    
    def prepare_dataset(self):
        """
        Prepare the dataset for training:
        - Extract toxicity labels as targets
        - Extract molecular fingerprint features
        - Remove rows with missing features or targets
        """
        # Get classification targets
        preprocessed_targets = self.data['toxicity'].values
        
        # Extract features from SMILES
        features = np.array([
            extract_features_from_smile(smile) 
            for smile in tqdm(self.data['norm_smile'].values)
        ])
        
        # Build dataset
        self.dataset['features'] = features.tolist()
        self.dataset['targets'] = preprocessed_targets
        
        # Remove rows with missing data
        self.dataset = self.dataset[self.dataset.notna().all(axis=1)]
        
    def get_scores(self):
        """
        Return mean ROC-AUC scores from cross-validation.
        
        Returns:
            Mean ROC-AUC score across all folds
        """
        return self.mean_scores

    def run_experiment(self):
        """
        Run the complete experiment pipeline:
        1. Preprocess SMILES
        2. Prepare dataset
        3. Run cross-validation with ROC-AUC scoring
        4. Calculate mean score
        """
        self.preprocess_smiles()
        self.prepare_dataset()
        
        scores = cross_val_score(
            estimator=self.model,
            X=np.array(self.dataset['features'].tolist()),
            y=self.dataset['targets'].values,
            cv=self.n_splits,
            n_jobs=-1,
            verbose=1,
            scoring=make_scorer(roc_auc_score)
        )
        
        self.mean_scores = np.mean(scores)

