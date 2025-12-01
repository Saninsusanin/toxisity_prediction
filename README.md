# Molecular Toxicity Prediction

This repository contains experiments for predicting molecular toxicity using machine learning approaches. 

## Project Structure

```
.
├── notebooks
│   ├── classification_best.ipynb
│   ├── regression_best.ipynb
│   ├── requirements.txt
│   ├── roberta_experiment.ipynb
│   └── utils
│       ├── experiment_runners.py
│       └── utils.py
├── README.md
└── Results_Table_Final.xlsx
```

## Modules

### `utils.py`

Contains common utility functions:
- **SMILES Processing**: `try_normalize()` - Normalize SMILES representations
- **Feature Extraction**: `extract_features_from_smile()` - Extract MACCSkeys fingerprints
- **Data Preprocessing**: 
  - `from_mg_per_kg_to_mol_per_kg()` - Unit conversion
  - `to_target_units()` - Apply log transformation
  - `preprocess_reg_targets()` - Complete target preprocessing pipeline
- **Cross-Validation**: 
  - `my_cross_val()` - Custom stratified cross-validation
  - `get_stratification_column()` - Create stratification by toxicity levels
- **Metrics**: `rmse()`, `get_mean_scores()`

### `experiment_runners.py`

Contains experiment runner classes:
- **`RegressionExperimentRunner`**: Run regression experiments for continuous toxicity prediction
- **`ClassificationExperimentRunner`**: Run classification experiments for categorical toxicity prediction

Both classes handle the complete ML pipeline:
1. Data loading
2. SMILES normalization
3. Feature extraction
4. Model training with cross-validation
5. Results evaluation

## Dataset Format Requirements

### Regression Pipeline (`RegressionExperimentRunner`)

**Required Columns:**
- `smile` (string): SMILES representation of the molecule
- `dose` (float): Toxicity dose in mg/kg (LD50 values)

**Example CSV:**
```csv
smile,dose
CCO,5000.0
c1ccccc1,2500.0
CC(=O)O,3000.0
```

**Notes:**
- SMILES strings will be automatically normalized
- Dose values will be converted from mg/kg to mol/kg
- Log transformation (-log10) is applied automatically
- Rows with missing values are filtered out
- Duplicate SMILES are removed

**Example Usage:**
```python
from experiment_runners import RegressionExperimentRunner
from sklearn.ensemble import RandomForestRegressor
from utils import rmse

model = RandomForestRegressor(n_jobs=-1)
runner = RegressionExperimentRunner(
    path_to_data='toxicity_regression.csv',  # CSV with 'smile' and 'dose' columns
    n_splits=5,
    model=model,
    metrics=[rmse]
)
runner.run_experiment()
```

---

### Classification Pipeline (`ClassificationExperimentRunner`)

**Required Columns:**
- `smile` (string): SMILES representation of the molecule
- `toxicity` (int or string): Binary toxicity label (0/1 or 'toxic'/'non-toxic')

**Example CSV:**
```csv
smile,toxicity
CCO,0
c1ccccc1,1
CC(=O)O,0
c1ccc(O)cc1,1
```

**Notes:**
- SMILES strings will be automatically normalized
- Toxicity labels can be binary (0/1) or categorical
- MACCSkeys fingerprints are extracted automatically
- ROC-AUC is used as the evaluation metric
- Rows with missing values are filtered out
- Duplicate SMILES are removed

**Example Usage:**
```python
from experiment_runners import ClassificationExperimentRunner
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_jobs=-1)
runner = ClassificationExperimentRunner(
    path_to_data='toxicity_classification.csv',  # CSV with 'smile' and 'toxicity' columns
    n_splits=5,
    model=model
)
runner.run_experiment()
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Quick Reference

### Dataset Format Summary

| Pipeline | Required Columns | Column Types | Notes |
|----------|-----------------|--------------|-------|
| **Regression** | `smile`, `dose` | string, float | dose in mg/kg (e.g., LD50 values) |
| **Classification** | `smile`, `toxicity` | string, int/string | binary labels (0/1 or toxic/non-toxic) |

### Output Features

Both pipelines automatically generate:
- **Features**: 167-dimensional MACCSkeys binary fingerprints
- **Targets**: 
  - Regression: -log10(mol/kg) transformed values
  - Classification: Original toxicity labels

### Using Individual Utility Functions

```python
from utils import try_normalize, extract_features_from_smile, preprocess_reg_targets
import numpy as np

# Normalize SMILES
smiles = ['CCO', 'c1ccccc1']
normalized = [try_normalize(s) for s in smiles]

# Extract molecular fingerprints (MACCSkeys)
features = [extract_features_from_smile(s) for s in normalized]
# Returns: List of 167-element binary vectors

# Preprocess regression targets (mg/kg → -log10(mol/kg))
doses = np.array([100.0, 50.0])  # mg/kg
targets = preprocess_reg_targets(normalized, doses)
# Returns: Array of transformed target values
```