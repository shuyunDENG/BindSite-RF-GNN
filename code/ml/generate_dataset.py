import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm 
import argparse

from pdb_processor import PDBProcessor
from extract_features import FeatureExtractor

def generate_dataset(pdb_dir, output_csv, max_pdbs=420):
    extractor = FeatureExtractor()
    all_samples = []
    
    pdb_files = list(Path(pdb_dir).glob("*.pdb"))[:max_pdbs]
    
    for pdb_file in tqdm(pdb_files, desc="Processing PDBs"):
        try:
            pdb = PDBProcessor(str(pdb_file))
            surface_atoms = pdb.get_surface_atoms()
            ligand_coords = pdb.get_ligand_coords()
            
            if len(ligand_coords) == 0:
                continue
            
            ligand_center = ligand_coords.mean(axis=0)
            
            for j, atom in enumerate(surface_atoms):
                point = atom.coord
                features, names = extractor.extract_features(pdb, point, target_atom=atom)
                dist_to_ligand = np.min(np.linalg.norm(ligand_coords - point, axis=1))
                
                sample = {
                    'pdb_id': pdb_file.stem,
                    'point_id': j,
                    'x': point[0], 'y': point[1], 'z': point[2], 
                    'lig_x': ligand_center[0], 'lig_y': ligand_center[1], 'lig_z': ligand_center[2],
                    **dict(zip(names, features)),
                    'dist_to_ligand': dist_to_ligand,
                    'label': 1 if dist_to_ligand < 4.0 else 0
                }
                all_samples.append(sample)
        except Exception as e:
            continue
    
    df = pd.DataFrame(all_samples)
    df.to_csv(output_csv, index=False)
    print(f"Saved: {len(df)} samples, {df['pdb_id'].nunique()} proteins")
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate binding site dataset from PDB files")
    parser.add_argument("--pdb_dir", type=str, default="../../data/coach420",
                        help="Path to PDB files directory")
    parser.add_argument("--output", type=str, default="../../data/binding_site_with_coords.csv",
                        help="Output CSV path")
    parser.add_argument("--max_pdbs", type=int, default=420,
                        help="Maximum number of PDB files to process")
    
    args = parser.parse_args()
    
    df_raw = generate_dataset(args.pdb_dir, args.output, args.max_pdbs)





