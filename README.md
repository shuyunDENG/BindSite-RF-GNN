# Protein-Ligand Binding Site Prediction

A comparative study of Machine Learning (Random Forest) and Deep Learning (Graph Neural Network) approaches for protein binding site prediction using the COACH420 dataset.

## Project Structure

```
Project/
├── Machine Learning vs. Deep Learning for Protein-Ligand Binding Site Prediction.pdf
├── README.md
├── code/
│   ├── ml/                                    # Machine Learning code
│   │   ├── ML_Binding_Site_Prediction.ipynb   # Main ML experiment notebook
│   │   ├── extract_features.py                # P2Rank-style feature extraction
│   │   ├── generate_dataset.py                # Dataset generation script
│   │   └── pdb_processor.py                   # PDB file processing utilities
│   └── dl/                                    # Deep Learning code
│       ├── DL_Binding_site_Prediction.py      # GNN model definition & training
│       ├── DL_Results_Analysis.ipynb          # DL results analysis notebook
│       ├── dl_evaluation_plots.py             # Evaluation visualization
│       └── best_gnn_model.pt                  # Trained GNN model weights
├── data/
│   ├── coach420/                              # Original PDB files (418 proteins)
│   ├── binding_site_with_coords.csv           # Full processed dataset
│   └── binding_site_with_coords_stratified.csv  # Stratified sampled dataset
└── figures/
    ├── ml/                                    # ML method figures
    │   ├── feature_importance.png             # Random Forest feature importance
    │   ├── sampling_strategy.png              # Neutral margin sampling visualization
    │   ├── success_rate_analysis.png          # Success rate by threshold
    │   └── rf_pred_*.png                      # RF 3D prediction visualizations
    ├── dl/                                    # DL method figures
    │   ├── dl_training_curves.png             # GNN training loss & metrics
    │   └── dl_*_detailed.png                  # GNN 3D prediction visualizations
    └── comparison/                            # Comparison figures
        ├── ml_roc_pr_curves.png               # ML ROC & PR curves
        ├── dl_roc_pr_curves.png               # DL ROC & PR curves
        └── success_rate_comparison.png        # ML vs DL success rate comparison
```

## Methods

### 1. Random Forest (ML Baseline)
- **Features**: 27 hand-crafted P2Rank-style features (protrusion, hydrophobicity, charge, etc.)
- **Sampling**: Neutral margin strategy (4-5.5Å boundary ignored)
- **Model**: RandomForestClassifier with class-balanced weights

### 2. Graph Neural Network (DL)
- **Architecture**: 6-layer TransformerConv with 4 attention heads
- **Input**: Protein structure as graph (atoms as nodes, k-NN edges)
- **Node features**: 10-dimensional (element type, coordinates, etc.)

## Results

### Point-level Metrics
| Metric | Random Forest | GNN | 
|--------|--------------|-----|
| ROC-AUC | 0.789 | 0.905 | 
| PR-AUC | 0.196 | 0.349 | 
| MCC | 0.220 | 0.347 | 

### Protein-level Metrics
| Metric | Random Forest | GNN |
|--------|--------------|-----|
| Best Success Rate | **70.2%** (@0.3) | 66.7% (@0.4) |
| Threshold Sensitivity | High (10.7-70.2%) | Low (63-67%) |

## Dataset

- **COACH420**: 418 proteins, 437,872 surface points
- **Class imbalance**: ~5% positive (binding sites)
- **Positive threshold**: Distance to ligand < 4.0Å
- **Negative threshold**: Distance to ligand ∈ [5.5, 15.0)Å

**Data source**: The COACH420 dataset can be downloaded from [p2rank-datasets](https://github.com/rdk/p2rank-datasets/tree/master/coach420). Place the PDB files in `data/coach420/`.

## Requirements

```
numpy
pandas
scikit-learn
torch
torch_geometric
matplotlib
```

## Usage

1. **Run ML experiment**: Open `code/ml/ML_Binding_Site_Prediction.ipynb`
2. **Run DL training**: Execute `code/dl/DL_Binding_site_Prediction.py` (trained on Vast.ai with coach420)
3. **DL results analysis**: See `code/dl/DL_Results_Analysis.ipynb`
