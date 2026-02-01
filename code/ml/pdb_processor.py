from Bio.PDB import PDBParser, NeighborSearch, Selection
from Bio.PDB.SASA import ShrakeRupley
import numpy as np
import warnings

class PDBProcessor:
    """Process PDB files for binding site prediction."""
    def __init__(self, pdb_path):
        self.parser = PDBParser(QUIET=True)
        self.structure = self.parser.get_structure('protein', pdb_path)
        self.model = self.structure[0]
        
        self.protein_atoms = []
        self.hetatm_atoms = []
        
        for atom in self.model.get_atoms():
            if atom.element == 'H':
                continue
            
            res = atom.get_parent()
            if res.id[0] == ' ':
                self.protein_atoms.append(atom)
            else:
                self.hetatm_atoms.append(atom)
        #KD-tree     
        self.ns = NeighborSearch(self.protein_atoms)
        
        #SASA
        sr = ShrakeRupley()
        sr.compute(self.structure, level="A") #A = Atom level
        
    def get_atom_coords(self):
        """Get coordinates of all protein atoms."""
        return np.array([a.coord for a in self.protein_atoms])
    
    def get_surface_atoms(self, sasa_threshold=0.1):
        """Get surface atoms based on SASA threshold."""
        surface_atoms = []
        for atom in self.protein_atoms:
            if hasattr(atom, 'sasa') and atom.sasa > sasa_threshold:
                surface_atoms.append(atom)
        return surface_atoms
    
    def get_neighbors(self, point, radius=6.0):
        """Query atoms within radius (for feature extraction)."""
        return self.ns.search(point, radius, level='A')
    
    def get_ligands(self):
        """Get valid ligand residues (exclude water, ions, buffers)."""
        ignore_res = {
            'HOH', 'WAT', 'H2O', 'DOD',  
            'NA', 'MG', 'CL', 'K', 'ZN', 'CA', 'FE', 'MN', 'CO', 'NI', 'CU',
            'SO4', 'PO4', 'GOL', 'EDO', 'PEG', 'DMS', 'ACT'  
        }
        
        ligands = []
        for residue in self.model.get_residues():
            if residue.id[0] == ' ':
                continue
            
            res_name = residue.get_resname().strip()
            if res_name in ignore_res:
                continue
                
            heavy_atoms = [a for a in residue if a.element != 'H']
            if len(heavy_atoms) >= 6:
                ligands.append(residue)
                
        return ligands
    
    def get_ligand_coords(self):
        """Get all ligand atom coordinates (for label generation)."""
        ligands = self.get_ligands()
        coords = []
        for lig in ligands:
            for atom in lig:
                if atom.element != 'H':
                    coords.append(atom.coord)
        return np.array(coords) if coords else np.array([]).reshape(0, 3)    
    
    @staticmethod
    def calculate_distance_weights(distances, cutoff=6.0):
        """P2Rank distance weight: w(d) = 1 - d/cutoff"""
        distances = np.array(distances)
        weights = 1 - distances / cutoff
        return np.clip(weights, 0, 1)
    
    def get_neighbors_with_weights(self, point, radius=6.0):
        """Query atoms within radius and compute distance weights."""
        neighbors = self.ns.search(point, radius, level='A')
        
        if not neighbors:
            return [], np.array([]), np.array([])
        
        distances = np.array([np.linalg.norm(a.coord - point) for a in neighbors])
        weights = self.calculate_distance_weights(distances, cutoff=radius)
        
        return neighbors, distances, weights

