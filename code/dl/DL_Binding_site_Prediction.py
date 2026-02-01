import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import TransformerConv, global_mean_pool
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, matthews_corrcoef
from sklearn.cluster import DBSCAN
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Element encoding (10 classes)
ELEMENTS = ['C', 'N', 'O', 'S', 'P', 'FE', 'ZN', 'MG', 'CA', 'OTHER']
ELEMENT_TO_IDX = {e: i for i, e in enumerate(ELEMENTS)}

AMINO_ACIDS = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 
               'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 
               'THR', 'TRP', 'TYR', 'VAL', 'OTHER']
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

def get_element_idx(element):
    element = element.upper().strip()
    return ELEMENT_TO_IDX.get(element, ELEMENT_TO_IDX['OTHER'])

def get_aa_idx(resname):
    resname = resname.upper().strip()
    return AA_TO_IDX.get(resname, AA_TO_IDX['OTHER'])


# PDB Parsing

def parse_pdb(pdb_path, include_hydrogen=False):
    """Parse PDB file, return protein_atoms and ligand_atoms."""
    protein_atoms = []
    ligand_atoms = []
    
    # Excluded HETATM (water, ions, buffers)
    EXCLUDE_HETERO = {'HOH', 'WAT', 'NA', 'CL', 'K', 'MG', 'CA', 'ZN', 'FE', 
                      'SO4', 'PO4', 'GOL', 'EDO', 'ACE', 'NH2', 'DMS', 'BME'}
    
    with open(pdb_path, 'r') as f:
        for line in f:
            if line.startswith('ATOM'):
                try:
                    atom_name = line[12:16].strip()
                    resname = line[17:20].strip()
                    resid = int(line[22:26].strip())
                    chain = line[21].strip()
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    element = line[76:78].strip() if len(line) > 76 else atom_name[0]
                    
                    if not include_hydrogen and element.upper() in ['H', 'D']:
                        continue
                    
                    protein_atoms.append({
                        'atom_name': atom_name,
                        'resname': resname,
                        'resid': resid,
                        'chain': chain,
                        'coord': np.array([x, y, z]),
                        'element': element
                    })
                except:
                    continue
                    
            elif line.startswith('HETATM'):
                try:
                    resname = line[17:20].strip()
                    if resname in EXCLUDE_HETERO:
                        continue
                    
                    element = line[76:78].strip() if len(line) > 76 else ''
                    if not include_hydrogen and element.upper() in ['H', 'D']:
                        continue
                    
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    
                    ligand_atoms.append({
                        'resname': resname,
                        'coord': np.array([x, y, z])
                    })
                except:
                    continue
    
    return protein_atoms, ligand_atoms


# Graph Construction (KNN-based)
def create_graph_from_pdb(pdb_path, k_neighbors=64, label_radius=4.0, 
                          neutral_margin=(4.0, 5.5), use_heavy_atoms=True):
    """
    Create PyTorch Geometric graph from PDB file.
    
    Args:
        pdb_path: Path to PDB file
        k_neighbors: Number of KNN neighbors
        label_radius: Positive label distance threshold (Å)
        neutral_margin: (min, max) - samples in this range are ignored
        use_heavy_atoms: True for all heavy atoms, False for Cα only
    """
    protein_atoms, ligand_atoms = parse_pdb(pdb_path)
    
    if len(protein_atoms) == 0 or len(ligand_atoms) == 0:
        return None
    
    # Optional: Cα only
    if not use_heavy_atoms:
        protein_atoms = [a for a in protein_atoms if a['atom_name'] == 'CA']
        if len(protein_atoms) < 10:
            return None
    
    coords = np.array([a['coord'] for a in protein_atoms])
    ligand_coords = np.array([a['coord'] for a in ligand_atoms])
    n_atoms = len(protein_atoms)
    
    # === Node features: element one-hot (10-dim) ===
    element_features = np.zeros((n_atoms, len(ELEMENTS)))
    for i, atom in enumerate(protein_atoms):
        idx = get_element_idx(atom['element'])
        element_features[i, idx] = 1.0
    x = torch.tensor(element_features, dtype=torch.float)
    
    # === Edges: KNN ===
    tree = cKDTree(coords)
    k = min(k_neighbors + 1, n_atoms) 
    distances, indices = tree.query(coords, k=k)
    
    # Build bidirectional edges
    src_list, dst_list, edge_dist_list = [], [], []
    for i in range(n_atoms):
        for j_idx in range(1, k): 
            j = indices[i, j_idx]
            d = distances[i, j_idx]
            src_list.extend([i, j])
            dst_list.extend([j, i])
            edge_dist_list.extend([d, d])
    
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    
    # === Edge features: raw distance ===
    edge_attr = torch.tensor(edge_dist_list, dtype=torch.float).unsqueeze(-1)
    
    # === Labels with neutral margin ===
    ligand_tree = cKDTree(ligand_coords)
    distances_to_ligand, _ = ligand_tree.query(coords, k=1)
    
    # Label: <4Å positive, >5.5Å negative, between ignored (-1)
    labels = np.full(n_atoms, -1, dtype=float)  
    labels[distances_to_ligand < label_radius] = 1.0  
    labels[distances_to_ligand > neutral_margin[1]] = 0.0 
    
    y = torch.tensor(labels, dtype=torch.float)
    
    # Coordinates for evaluation
    pos = torch.tensor(coords, dtype=torch.float)
    lig_pos = torch.tensor(ligand_coords, dtype=torch.float)
    
    n_positive = int((labels == 1).sum())
    n_negative = int((labels == 0).sum())
    
    if n_positive == 0:
        return None
    
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, pos=pos)
    data.lig_pos = lig_pos
    data.n_atoms = n_atoms
    data.n_positive = n_positive
    data.n_negative = n_negative
    
    return data



def prepare_dataset(pdb_dir, k_neighbors=16, use_heavy_atoms=True):
    """Build dataset from PDB directory."""
    pdb_dir = Path(pdb_dir)
    pdb_files = list(pdb_dir.glob('*.pdb')) + list(pdb_dir.glob('*.ent'))
    
    graphs = []
    pdb_ids = []
    
    for pdb_file in tqdm(pdb_files, desc="Building graphs"):
        pdb_id = pdb_file.stem
        
        try:
            graph = create_graph_from_pdb(
                pdb_file, 
                k_neighbors=k_neighbors,
                use_heavy_atoms=use_heavy_atoms
            )
            
            if graph is not None:
                graph.pdb_id = pdb_id
                graphs.append(graph)
                pdb_ids.append(pdb_id)
        except Exception as e:
            print(f"Error processing {pdb_id}: {e}")
            continue
    
    print(f"\n=== Dataset Statistics ===")
    print(f"Total proteins: {len(graphs)}")
    if graphs:
        avg_nodes = np.mean([g.n_atoms for g in graphs])
        avg_pos_ratio = np.mean([g.n_positive / (g.n_positive + g.n_negative) for g in graphs])
        print(f"Avg nodes/protein: {avg_nodes:.1f}")
        print(f"Avg positive ratio: {avg_pos_ratio:.3f}")
    
    return graphs, pdb_ids

# GaussianRBF Distance Encoding (inspired by PeSTo)
class GaussianRBF(nn.Module):
    """Gaussian Radial Basis Function for distance encoding."""
    def __init__(self, d_min=0, d_max=16.0, num_rbf=16):
        super().__init__()
        self.centers = torch.linspace(d_min, d_max, num_rbf)
        self.beta = (num_rbf / (d_max - d_min)) ** 2

    def forward(self, d):
        centers = self.centers.to(d.device).view(1, -1)
        return torch.exp(-self.beta * (d - centers) ** 2)

# GNN Model
class MultiScaleGNNBlock(nn.Module):
    def __init__(self, channels, heads=4, dropout=0.1, edge_dim=16): # edge_dim改为16
        super().__init__()
        self.conv = TransformerConv(
            channels, channels, 
            heads=heads, 
            concat=False, 
            dropout=dropout,
            edge_dim=edge_dim 
        )
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, edge_index, edge_attr):
        x_new = self.conv(x, edge_index, edge_attr)
        x_new = self.norm(x_new)
        x = F.gelu(x_new) + x # Residual connection
        x = self.dropout(x)
        return x

class BindingSiteGNN(nn.Module):
    """GNN model for binding site prediction."""
    def __init__(self, in_channels, hidden_channels=64, num_layers=6, 
                 heads=4, dropout=0.1):
        super().__init__()
        
        self.node_emb = nn.Linear(in_channels, hidden_channels)
        self.rbf = GaussianRBF(d_min=0, d_max=16.0, num_rbf=16)

        self.layers = nn.ModuleList([
            MultiScaleGNNBlock(hidden_channels, heads, dropout, edge_dim=16)
            for _ in range(num_layers)
        ])
        
        self.output_mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1) 
        )
    
    def forward(self, data):
        x, edge_index, edge_dist = data.x, data.edge_index, data.edge_attr  
        x = self.node_emb(x)     
        edge_attr = self.rbf(edge_dist)  # Distance -> 16-dim RBF

        for layer in self.layers:
            x = layer(x, edge_index, edge_attr)
        
        out = self.output_mlp(x)
        return out.squeeze(-1)



# Training and Evaluation
def compute_class_weights(graphs):
    """Compute class weight for imbalanced data."""
    total_pos = sum(g.n_positive for g in graphs)
    total_neg = sum(g.n_negative for g in graphs)
    
    if total_pos == 0:
        return 1.0
    
    weight = total_neg / total_pos
    return min(weight, 20.0)  


def masked_bce_loss(pred, target, pos_weight):
    """BCE loss ignoring samples with target=-1."""
    mask = target >= 0
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    
    pred_masked = pred[mask]
    target_masked = target[mask]
    
    pw = pos_weight.to(pred.device)  
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    return criterion(pred_masked, target_masked)

def train_epoch(model, loader, optimizer, pos_weight, device):
    model.train()
    total_loss = 0
    n_batches = 0
    
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        
        out = model(batch)
        loss = masked_bce_loss(out, batch.y, pos_weight)
        
        if loss.requires_grad:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / max(n_batches, 1)

@torch.no_grad()
def evaluate(model, graphs, device, batch_size=8):
    """Evaluate point-level metrics."""
    model.eval()
    all_preds, all_labels = [], []
    
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    
    for batch in loader:
        batch = batch.to(device) 
        out = model(batch)
        probs = torch.sigmoid(out)
        
        mask = batch.y >= 0
        preds = probs[mask].cpu().numpy()
        labels = batch.y[mask].cpu().numpy()
        
        all_preds.append(preds)
        all_labels.append(labels)
    
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    
    roc_auc = roc_auc_score(labels, preds) if len(np.unique(labels)) > 1 else 0.5
    precision, recall, _ = precision_recall_curve(labels, preds)
    pr_auc = auc(recall, precision)
    
    pred_binary = (preds > 0.5).astype(int)
    mcc = matthews_corrcoef(labels, pred_binary)
    
    return {
        'roc_auc': roc_auc, 
        'pr_auc': pr_auc, 
        'mcc': mcc
    }


# Success Rate Evaluation (DCC criterion)
@torch.no_grad()
def compute_success_rate(graphs, model, device, threshold=0.3, dcc_cutoff=4.0):
    """Compute Success Rate: predicted pocket center within dcc_cutoff of ligand."""
    model.eval()
    results = []
    
    for graph in graphs:
        graph = graph.to(device)
        
        out = model(graph)
        pred_prob = torch.sigmoid(out).cpu().numpy()
        
        coords = graph.pos.cpu().numpy()
        lig_coords = graph.lig_pos.cpu().numpy()
        
        pred_pos_mask = pred_prob >= threshold
        
        if pred_pos_mask.sum() == 0:
            results.append({
                'pdb_id': graph.pdb_id, 
                'success': False, 
                'dcc': np.inf,
                'n_predicted': 0
            })
            continue
        
        
        pred_pos_mask = pred_prob >= threshold
        pred_coords = coords[pred_pos_mask]
        pred_probs = pred_prob[pred_pos_mask]
        
        # DBSCAN cluster
        if len(pred_coords) >= 15:
            clustering = DBSCAN(eps=2.0, min_samples=10).fit(pred_coords)
            cluster_labels = clustering.labels_
            unique_labels = set(cluster_labels) - {-1}
            
            if unique_labels:
                best_label = max(unique_labels,
                                key=lambda l: pred_probs[cluster_labels == l].sum())
                mask = cluster_labels == best_label
                
                weights = pred_probs[mask] ** 3
                pocket_center = np.average(pred_coords[mask], axis=0, weights=weights)
            else:
                weights = pred_probs ** 3
                pocket_center = np.average(pred_coords, axis=0, weights=weights)
        else:
            weights = pred_probs ** 3
            pocket_center = np.average(pred_coords, axis=0, weights=weights)
        
        # DCC: distance from predicted center to nearest ligand atom
        distances = np.linalg.norm(lig_coords - pocket_center, axis=1)
        dcc = distances.min()
        
        results.append({
            'pdb_id': graph.pdb_id, 
            'success': dcc <= dcc_cutoff, 
            'dcc': dcc,
            'n_predicted': pred_pos_mask.sum()
        })
    
    import pandas as pd
    results_df = pd.DataFrame(results)
    success_rate = results_df['success'].mean()
    
    return success_rate, results_df


# Main Training Function

def main(pdb_dir, use_heavy_atoms=True, epochs=50, batch_size=4, 
         hidden_channels=64, num_layers=6, k_neighbors=64):
    device = torch.device('cuda' if torch.cuda.is_available() else 
                         'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("\n" + "="*60)
    print("Building dataset from PDB files...")
    print("="*60)
    
    graphs, pdb_ids = prepare_dataset(
        pdb_dir, 
        k_neighbors=k_neighbors,
        use_heavy_atoms=use_heavy_atoms
    )
    
    if len(graphs) < 10:
        print("Too few valid proteins!")
        return None, None
    
    # Train/Test split (80/20, protein-level)
    n_proteins = len(graphs)
    indices = np.arange(n_proteins)
    np.random.seed(42)
    np.random.shuffle(indices)
    
    split = int(0.8 * n_proteins)
    train_indices = indices[:split]
    test_indices = indices[split:]
    
    train_graphs = [graphs[i] for i in train_indices]
    test_graphs = [graphs[i] for i in test_indices]
    
    print(f"\nTrain: {len(train_graphs)} proteins")
    print(f"Test:  {len(test_graphs)} proteins")
    
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    
    in_channels = graphs[0].x.shape[1]
    model = BindingSiteGNN(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        heads=4,
        dropout=0.1
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {n_params:,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    pos_weight_value = compute_class_weights(train_graphs)
    pos_weight = torch.tensor([pos_weight_value]).to(device)
    print(f"Positive class weight: {pos_weight_value:.2f}")
    
    print("\n" + "="*60)
    print("Training...")
    print("="*60)
    
    best_test_auc = 0
    
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, pos_weight, device)
        scheduler.step()
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            train_metrics = evaluate(model, train_graphs[:50], device)  # 采样评估
            test_metrics = evaluate(model, test_graphs, device)
            
            print(f"Epoch {epoch+1:3d}: Loss={train_loss:.4f} | "
                  f"Train AUC={train_metrics['roc_auc']:.4f} | "
                  f"Test AUC={test_metrics['roc_auc']:.4f} PR={test_metrics['pr_auc']:.4f} "
                  f"MCC={test_metrics['mcc']:.4f}")
            
            if test_metrics['roc_auc'] > best_test_auc:
                best_test_auc = test_metrics['roc_auc']
                torch.save(model.state_dict(), 'best_gnn_model.pt')
    
    print("\n" + "="*60)
    print("Final Evaluation - Success Rate")
    print("="*60)
    
    model.load_state_dict(torch.load('best_gnn_model.pt', weights_only=True))
    
    for thresh in [0.5, 0.4, 0.3, 0.2, 0.1]:
        sr, details = compute_success_rate(test_graphs, model, device, thresh)
        n_success = details['success'].sum()
        print(f"Threshold {thresh}: {sr*100:.1f}% ({n_success}/{len(details)})")
    
    return model, test_graphs


def visualize_prediction(graph, model, device, save_path):
    """Visualize prediction results for a single protein."""
    import matplotlib
    matplotlib.use('Agg')  
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    model.eval()
    with torch.no_grad():
        g = graph.to(device)
        out = model(g)
        pred_prob = torch.sigmoid(out).cpu().numpy()
    
    coords = graph.pos.cpu().numpy()
    lig_coords = graph.lig_pos.cpu().numpy()
    
    fig = plt.figure(figsize=(12, 5))
    
    # Plot 1: Prediction probability heatmap
    ax1 = fig.add_subplot(121, projection='3d')
    scatter = ax1.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                          c=pred_prob, cmap='YlOrRd', s=3, alpha=0.6)
    ax1.scatter(lig_coords[:, 0], lig_coords[:, 1], lig_coords[:, 2],
                c='green', s=80, marker='*', label='Ligand')
    ax1.set_title(f'{graph.pdb_id} - Prediction Probability')
    ax1.legend()
    plt.colorbar(scatter, ax=ax1, shrink=0.5)
    
    # Plot 2: High confidence predictions
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                c='lightgray', s=1, alpha=0.2)
    high_conf = pred_prob >= 0.5
    if high_conf.sum() > 0:
        ax2.scatter(coords[high_conf, 0], coords[high_conf, 1], coords[high_conf, 2],
                    c='red', s=15, alpha=0.8, label=f'Predicted ({high_conf.sum()})')
    ax2.scatter(lig_coords[:, 0], lig_coords[:, 1], lig_coords[:, 2],
                c='green', s=80, marker='*', label='Ligand')
    ax2.set_title('High Confidence Predictions (>0.5)')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    pdb_dir = "/home/user/coach420"
    
    model, test_graphs = main(
        pdb_dir=pdb_dir,
        use_heavy_atoms=True,
        epochs=50,
        batch_size=1,
        hidden_channels=96,
        num_layers=6,
        k_neighbors=32
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.load_state_dict(torch.load('best_gnn_model.pt', weights_only=True))
    
    print("Generating visualizations...")
    
    for i in range(min(5, len(test_graphs))):
        save_path = f"/home/user/pred_{test_graphs[i].pdb_id}.png"
        visualize_prediction(test_graphs[i], model, device, save_path)
    
    print("\nDone! Check /home/user/ for PNG files.")