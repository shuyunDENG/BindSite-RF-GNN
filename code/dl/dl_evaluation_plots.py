
import torch
from torch_geometric.loader import DataLoader
    
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc, roc_auc_score

    
# ROC and PR Curves (requires model + data)
def plot_roc_pr_curves_from_model(model, test_graphs, device):
    
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        loader = DataLoader(test_graphs, batch_size=8, shuffle=False)
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            probs = torch.sigmoid(out)
            
            # Only take labeled samples (not neutral margin)
            mask = batch.y >= 0
            preds = probs[mask].cpu().numpy()
            labels = batch.y[mask].cpu().numpy()
            
            all_preds.append(preds)
            all_labels.append(labels)
    
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    
    # Calculate curves
    fpr, tpr, roc_thresholds = roc_curve(labels, preds)
    roc_auc = auc(fpr, tpr)
    
    precision, recall, pr_thresholds = precision_recall_curve(labels, preds)
    pr_auc = auc(recall, precision)
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # ROC Curve
    ax1 = axes[0]
    ax1.plot(fpr, tpr, 'b-', linewidth=2, label=f'GNN (AUC = {roc_auc:.3f})')
    ax1.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC = 0.500)')
    ax1.fill_between(fpr, tpr, alpha=0.2)
    ax1.set_xlabel('False Positive Rate', fontsize=11)
    ax1.set_ylabel('True Positive Rate', fontsize=11)
    ax1.set_title('ROC Curve - GNN Model', fontsize=12)
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    
    # PR Curve
    ax2 = axes[1]
    baseline_pr = labels.mean()  # Proportion of positives
    ax2.plot(recall, precision, 'r-', linewidth=2, label=f'GNN (AUC = {pr_auc:.3f})')
    ax2.axhline(y=baseline_pr, color='k', linestyle='--', linewidth=1, 
                label=f'Random (AUC = {baseline_pr:.3f})')
    ax2.fill_between(recall, precision, alpha=0.2, color='red')
    ax2.set_xlabel('Recall', fontsize=11)
    ax2.set_ylabel('Precision', fontsize=11)
    ax2.set_title('Precision-Recall Curve - GNN Model', fontsize=12)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    
    plt.tight_layout()
    plt.savefig('dl_roc_pr_curves.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: dl_roc_pr_curves.png")
    
    print(f"\nFinal Test Metrics:")
    print(f"  ROC-AUC: {roc_auc:.4f}")
    print(f"  PR-AUC:  {pr_auc:.4f}")
    
    return roc_auc, pr_auc


