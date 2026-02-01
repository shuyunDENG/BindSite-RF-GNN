import numpy as np
from typing import List, Tuple
from pdb_processor import PDBProcessor


# Kyte-Doolittle hydrophobicity scale
KYTE_DOOLITTLE = {
    'ILE': 4.5, 'VAL': 4.2, 'LEU': 3.8, 'PHE': 2.8, 'CYS': 2.5,
    'MET': 1.9, 'ALA': 1.8, 'GLY': -0.4, 'THR': -0.7, 'SER': -0.8,
    'TRP': -0.9, 'TYR': -1.3, 'PRO': -1.6, 'HIS': -3.2, 'GLU': -3.5,
    'GLN': -3.5, 'ASP': -3.5, 'ASN': -3.5, 'LYS': -3.9, 'ARG': -4.5
}

# Residue categories
HYDROPHOBIC_RESIDUES = {'ALA', 'VAL', 'ILE', 'LEU', 'MET', 'PHE', 'TRP', 'PRO', 'GLY'}
HYDROPHILIC_RESIDUES = {'SER', 'THR', 'CYS', 'TYR', 'ASN', 'GLN', 'ASP', 'GLU', 'LYS', 'ARG', 'HIS'}
ALIPHATIC_RESIDUES = {'ALA', 'VAL', 'ILE', 'LEU', 'MET'}
AROMATIC_RESIDUES = {'PHE', 'TYR', 'TRP'}
POLAR_RESIDUES = {'SER', 'THR', 'ASN', 'GLN', 'TYR', 'CYS'}
IONIZABLE_RESIDUES = {'ASP', 'GLU', 'LYS', 'ARG', 'HIS'}
BASIC_RESIDUES = {'LYS', 'ARG', 'HIS'}
ACIDIC_RESIDUES = {'ASP', 'GLU'}
POSITIVE_RESIDUES = {'LYS', 'ARG', 'HIS'}
NEGATIVE_RESIDUES = {'ASP', 'GLU'}
HYDROXYL_RESIDUES = {'SER', 'THR', 'TYR'}
AMIDE_RESIDUES = {'ASN', 'GLN'}
SULFUR_RESIDUES = {'CYS', 'MET'}

# Van der Waals radii (Bondi, 1964)
VDW_RADII = {
    'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80, 'H': 1.20,
    'P': 1.80, 'F': 1.47, 'CL': 1.75, 'BR': 1.85, 'I': 1.98
}

# masse atome
ATOM_MASS = {
    'C': 12.0, 'N': 14.0, 'O': 16.0, 'S': 32.0, 'H': 1.0,
    'P': 31.0, 'F': 19.0, 'CL': 35.5, 'BR': 80.0, 'I': 127.0
}

# Hydrogen bond donors/acceptors
HBOND_DONORS = {'N'}
HBOND_ACCEPTORS = {'O', 'N'}

# Aromatic ring atom names
AROMATIC_ATOM_NAMES = {'CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ', 'CH2', 'CZ2', 'CZ3', 'CE3', 'NE1'}


class FeatureExtractor:
    
    def __init__(self, 
                 feature_radius: float = 6.0,
                 protrusion_radius: float = 10.0):
        self.feature_radius = feature_radius
        self.protrusion_radius = protrusion_radius
    
    def get_atom_features(self, atom) -> dict:
        """Get physicochemical features for a single atom."""
        res = atom.get_parent()
        res_name = res.get_resname().strip()
        element = atom.element.upper()
        atom_name = atom.name.strip()
        
        # Residue-level binary features
        is_hydrophobic = 1.0 if res_name in HYDROPHOBIC_RESIDUES else 0.0
        is_hydrophilic = 1.0 if res_name in HYDROPHILIC_RESIDUES else 0.0
        is_aliphatic = 1.0 if res_name in ALIPHATIC_RESIDUES else 0.0
        is_polar = 1.0 if res_name in POLAR_RESIDUES else 0.0
        is_ionizable = 1.0 if res_name in IONIZABLE_RESIDUES else 0.0
        is_basic = 1.0 if res_name in BASIC_RESIDUES else 0.0
        is_acidic = 1.0 if res_name in ACIDIC_RESIDUES else 0.0
        is_hydroxyl = 1.0 if res_name in HYDROXYL_RESIDUES else 0.0
        is_amide = 1.0 if res_name in AMIDE_RESIDUES else 0.0
        is_sulfur_res = 1.0 if res_name in SULFUR_RESIDUES else 0.0
        is_positive = 1.0 if res_name in POSITIVE_RESIDUES else 0.0
        is_negative = 1.0 if res_name in NEGATIVE_RESIDUES else 0.0
        
        # Aromaticity (residue + atom name)
        is_aromatic_res = res_name in AROMATIC_RESIDUES
        is_aromatic = 1.0 if (is_aromatic_res and atom_name in AROMATIC_ATOM_NAMES) else 0.0
        
        # Continuous feature
        hydropathy_index = KYTE_DOOLITTLE.get(res_name, 0.0)
        
        # Atom-level features
        is_hbond_donor = 1.0 if element in HBOND_DONORS else 0.0
        is_hbond_acceptor = 1.0 if element in HBOND_ACCEPTORS else 0.0
        is_hbond_both = 1.0 if element == 'N' else 0.0  # N可同时是供体和受体
        
        # Element type (one-hot)
        is_carbon = 1.0 if element == 'C' else 0.0
        is_nitrogen = 1.0 if element == 'N' else 0.0
        is_oxygen = 1.0 if element == 'O' else 0.0
        is_sulfur = 1.0 if element == 'S' else 0.0
        
        mass = ATOM_MASS.get(element, 12.0)
        
        return {
            'hydrophobic': is_hydrophobic,
            'hydrophilic': is_hydrophilic,
            'aliphatic': is_aliphatic,
            'aromatic': is_aromatic,
            'polar': is_polar,
            'ionizable': is_ionizable,
            'basic': is_basic,
            'acidic': is_acidic,
            'hydroxyl': is_hydroxyl,
            'amide': is_amide,
            'sulfur_res': is_sulfur_res,
            'posCharge': is_positive,
            'negCharge': is_negative,
            'hydropathy_index': hydropathy_index,
            'hBondDonor': is_hbond_donor,
            'hBondAcceptor': is_hbond_acceptor,
            'hBondDonorAcceptor': is_hbond_both,
            'is_carbon': is_carbon,
            'is_nitrogen': is_nitrogen,
            'is_oxygen': is_oxygen,
            'is_sulfur': is_sulfur,
            'mass': mass,
        }
    
    def extract_features(self, pdb_processor, target_point: np.ndarray, 
                        target_atom=None) -> Tuple[np.ndarray, List[str]]:
        """Extract 27-dimensional feature vector for a surface point."""
        features = {}
        
        # === Geometric features ===
        # Protrusion: atom count within 10Å
        neighbors_10A = pdb_processor.get_neighbors(target_point, radius=self.protrusion_radius)
        features['protrusion'] = float(len(neighbors_10A))
        # Atoms: count within 6Å
        neighbors_6A = pdb_processor.get_neighbors(target_point, radius=self.feature_radius)
        features['atoms'] = float(len(neighbors_6A))
        
        # === Point-specific feature ===
        if target_atom is not None and hasattr(target_atom, 'bfactor'):
            features['bfactor'] = float(target_atom.bfactor)
        else:
            features['bfactor'] = 0.0
        
        # === Neighborhood aggregated features (distance-weighted within 6Å) ===
        neighbors, distances, weights = pdb_processor.get_neighbors_with_weights(
            target_point, radius=self.feature_radius
        )
        
        if len(neighbors) == 0:
            # No neighbors: set all to 0
            features['hydrophobic'] = 0.0
            features['hydrophilic'] = 0.0
            features['aliphatic'] = 0.0
            features['aromatic'] = 0.0
            features['polar'] = 0.0
            features['ionizable'] = 0.0
            features['basic'] = 0.0
            features['acidic'] = 0.0
            features['hydroxyl'] = 0.0
            features['amide'] = 0.0
            features['sulfur_res'] = 0.0
            features['posCharge'] = 0.0
            features['negCharge'] = 0.0
            features['hydrophatyIndex'] = 0.0
            features['hBondDonor'] = 0.0
            features['hBondAcceptor'] = 0.0
            features['hBondDonorAcceptor'] = 0.0
            features['atomC'] = 0.0
            features['atomN'] = 0.0
            features['atomO'] = 0.0
            features['sulfur'] = 0.0
            features['hDonorAtoms'] = 0.0
            features['hAcceptorAtoms'] = 0.0
            features['atomDensity'] = 0.0
        else:
            sums = {
                'hydrophobic': 0.0, 'hydrophilic': 0.0, 'aliphatic': 0.0,
                'aromatic': 0.0, 'polar': 0.0, 'ionizable': 0.0,
                'basic': 0.0, 'acidic': 0.0, 'hydroxyl': 0.0,
                'amide': 0.0, 'sulfur_res': 0.0,
                'posCharge': 0.0, 'negCharge': 0.0,
                'hydropathy_index': 0.0,
                'hBondDonor': 0.0, 'hBondAcceptor': 0.0, 'hBondDonorAcceptor': 0.0,
                'is_carbon': 0.0, 'is_nitrogen': 0.0, 'is_oxygen': 0.0, 'is_sulfur': 0.0,
            }
            
            h_donor_atoms = 0
            h_acceptor_atoms = 0
            
            # Distance-weighted aggregation
            for atom, w in zip(neighbors, weights):
                props = self.get_atom_features(atom)
                
                for key in sums:
                    if key in props:
                        sums[key] += props[key] * w
                
                # Unweighted counts
                if atom.element == 'N':
                    h_donor_atoms += 1
                if atom.element in {'O', 'N'}:
                    h_acceptor_atoms += 1
            
            features['hydrophobic'] = sums['hydrophobic']
            features['hydrophilic'] = sums['hydrophilic']
            features['aliphatic'] = sums['aliphatic']
            features['aromatic'] = sums['aromatic']
            features['polar'] = sums['polar']
            features['ionizable'] = sums['ionizable']
            features['basic'] = sums['basic']
            features['acidic'] = sums['acidic']
            features['hydroxyl'] = sums['hydroxyl']
            features['amide'] = sums['amide']
            features['sulfur_res'] = sums['sulfur_res']
            features['posCharge'] = sums['posCharge']
            features['negCharge'] = sums['negCharge']
            features['hydrophatyIndex'] = sums['hydropathy_index']
            features['hBondDonor'] = sums['hBondDonor']
            features['hBondAcceptor'] = sums['hBondAcceptor']
            features['hBondDonorAcceptor'] = sums['hBondDonorAcceptor']
            features['atomC'] = sums['is_carbon']
            features['atomN'] = sums['is_nitrogen']
            features['atomO'] = sums['is_oxygen']
            features['sulfur'] = sums['is_sulfur']
            features['hDonorAtoms'] = float(h_donor_atoms)
            features['hAcceptorAtoms'] = float(h_acceptor_atoms)
            features['atomDensity'] = float(np.sum(weights))
        
        # Feature names (P2Rank naming style)
        feature_names = [
            'protrusion',
            'atoms',
            'bfactor',
            'hydrophobic',
            'hydrophilic',
            'aliphatic',
            'aromatic',
            'polar',
            'ionizable',
            'basic',
            'acidic',
            'hydroxyl',
            'amide',
            'sulfur_res',
            'posCharge',
            'negCharge',
            'hydrophatyIndex',
            'hBondDonor',
            'hBondAcceptor',
            'hBondDonorAcceptor',
            'hDonorAtoms',
            'hAcceptorAtoms',
            'atomC',
            'atomN',
            'atomO',
            'sulfur',
            'atomDensity',
        ]
        
        feature_values = np.array([features[name] for name in feature_names])
        return feature_values, feature_names
    
    def extract_features_batch(self, pdb_processor, surface_atoms: list) -> Tuple[np.ndarray, List[str]]:
        """Extract features for all surface atoms."""
        all_features = []
        feature_names = None
        
        for atom in surface_atoms:
            point = atom.coord
            feat, names = self.extract_features(pdb_processor, point, target_atom=atom)
            all_features.append(feat)
            if feature_names is None:
                feature_names = names
        
        return np.array(all_features), feature_names

