"""
Utility functions for molecular toxicity prediction.

This module contains common utility functions used across different experiments
for processing SMILES molecular representations and preparing data for machine learning models.
"""

import numpy as np
import pandas as pd
from typing import List
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize.rdMolStandardize import StandardizeSmiles as smiles_normalizer
from sklearn.metrics import mean_squared_error
from tqdm.autonotebook import tqdm


def try_normalize(smile: str) -> str:
    """
    Attempt to normalize the molecule representation in SMILES format.
    
    Args:
        smile: SMILES string representation of a molecule
        
    Returns:
        Normalized SMILES string, or np.nan if normalization fails
    """
    try:
        return smiles_normalizer(smile)
    except Exception as e:
        print(e, end='\n\n')
        print(smile)
        return np.nan


def from_mg_per_kg_to_mol_per_kg(smiles_formula: str, mg_per_kg: float) -> float:
    """
    Convert dose from mg/kg to mol/kg.
    
    First converts from SMILES to Mol object to get exact molecular weight,
    then performs the unit conversion.
    
    Args:
        smiles_formula: SMILES string representation of a molecule
        mg_per_kg: Dose in mg/kg
        
    Returns:
        Dose in mol/kg, or np.nan if conversion fails
    """
    try:
        mol_weight = ExactMolWt(Chem.MolFromSmiles(smiles_formula))
        return mg_per_kg / (mol_weight * 1e3)
    except Exception as e:
        print(e)
        print(smiles_formula)
        return np.nan


def to_target_units(mol_per_kgs: np.ndarray) -> np.ndarray:
    """
    Convert mol/kg values to Syntelly benchmark units using -log10 transformation.
    
    Args:
        mol_per_kgs: Array of doses in mol/kg
        
    Returns:
        Array of transformed values
    """
    return -np.log10(mol_per_kgs)


def preprocess_reg_targets(smiles: np.ndarray, fracs: np.ndarray) -> np.ndarray:
    """
    Combine two preprocessing steps for regression target values:
    1. Convert from mg/kg to mol/kg
    2. Apply logarithmic transformation
    
    Args:
        smiles: Array of SMILES strings
        fracs: Array of doses in mg/kg
        
    Returns:
        Array of preprocessed target values
    """
    func = from_mg_per_kg_to_mol_per_kg
    mol_per_kg_values = [
        func(smile, frac) 
        for smile, frac in tqdm(zip(smiles, fracs), total=len(smiles))
    ]
    return to_target_units(mol_per_kg_values)


def extract_features_from_smile(smile: str) -> List[int]:
    """
    Extract molecular fingerprint from SMILES string using MACCSkeys.
    
    Returns a binary vector indicating the presence or absence of 
    each substructure in the molecule.
    
    Args:
        smile: SMILES string representation of a molecule
        
    Returns:
        Binary feature vector as a list, or np.nan if extraction fails
    """
    try:
        return list(MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles(smile)))
    except Exception as e:
        print(e)
        print(smile)
        return np.nan


def get_stratification_column(dose: np.ndarray) -> np.ndarray:
    """
    Create a stratification column based on dose data for cross-validation.
    
    Ensures each fold contains both highly toxic and less toxic compounds.
    Creates three categories:
    - 0: Medium toxicity (between 0.1 and 0.9 quantiles)
    - 1: High toxicity (below 0.1 quantile - lower dose needed)
    - 2: Low toxicity (above 0.9 quantile - higher dose needed)
    
    Args:
        dose: Array of dose values
        
    Returns:
        Array of stratification labels (0, 1, or 2)
    """
    very_toxic, non_toxic = np.quantile(dose, [0.1, 0.9])
    stratification_column = np.zeros(dose.shape)
    very_toxic_indices = dose < very_toxic
    non_toxic_indices = dose > non_toxic
    stratification_column[very_toxic_indices] = 1
    stratification_column[non_toxic_indices] = 2
    
    return stratification_column


def rmse(true_y, pred_y):
    """
    Calculate Root Mean Squared Error.
    
    Args:
        true_y: True target values
        pred_y: Predicted values
        
    Returns:
        RMSE score
    """
    return mean_squared_error(true_y, pred_y, squared=False)


def my_cross_val(
    model, 
    dataset: pd.DataFrame, 
    folderer, 
    metrics: list, 
    stratification_column, 
    refit=True
):
    """
    Custom cross-validation implementation that allows stratification by a custom column.
    
    Standard scikit-learn cross-validation cannot stratify by a column other than the target.
    This implementation stratifies by a special column with 3 values (toxicity categories).
    
    Args:
        model: Model with fit and predict interface
        dataset: DataFrame with 'features' and 'targets' columns
        folderer: Cross-validation splitter (e.g., StratifiedKFold)
        metrics: List of metric functions to evaluate
        stratification_column: Custom column values for stratification
        refit: Whether to refit model on full dataset after cross-validation
        
    Returns:
        Tuple of (trained_model, metric_values_dict)
        metric_values_dict maps fold_id to dict of metric names and values
    """
    metric_values = {}

    for fold_id, (train_indices, test_indices) in enumerate(
        folderer.split(dataset, stratification_column)
    ):
        # Prepare fold data
        curr_train_x = np.array(dataset['features'].values[train_indices].tolist())
        curr_train_y = dataset['targets'].values[train_indices]
        curr_test_x = np.array(dataset['features'].values[test_indices].tolist())
        curr_test_y = dataset['targets'].values[test_indices]
        
        # Train and evaluate
        model.fit(curr_train_x, curr_train_y)
        curr_pred_y = model.predict(curr_test_x)
        
        # Calculate metrics
        metric_values[fold_id] = {
            metric.__name__: metric(curr_test_y, curr_pred_y) 
            for metric in metrics
        }
        print(metric_values[fold_id])
    
    # Refit on full dataset
    if refit:
        model.fit(
            np.array(dataset['features'].tolist()), 
            dataset['targets'].values
        )
    
    return model, metric_values


def get_mean_scores(scores):
    """
    Calculate mean scores from a dictionary of fold scores.
    
    Args:
        scores: Dictionary mapping fold_id to dict of metric scores
        
    Returns:
        pandas Series with mean value for each metric
    """
    return pd.DataFrame().from_records(list(scores.values())).mean()

