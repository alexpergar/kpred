"""
Molecular preprocessing pipeline for protein-ligand complex featurization.
This module processes PDB structures and SDF ligands into PyTorch Geometric data objects.
"""


import os
import torch
import numpy as np
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem import rdchem, AllChem
from Bio.PDB import PDBParser, DSSP, is_aa
from scipy.spatial.distance import cdist


# ---------- INPUT FILES (EXAMPLE) ----------
pocket_pdb = "/home/alex/Documents/kpred/data/processed/6r8o_pocket_clean.pdb"
ligand_sdf = "/home/alex/Documents/kpred/data/raw/pdbbind/P-L/2011-2019/6r8o/6r8o_ligand.sdf"


# ---------- CONFIGURATION ----------
CONTACT_CUTOFF = 5.0   # Å cutoff for protein-ligand edges
OUT_DIR = "/home/alex/Desktop"

# ---------- FEATURE HELPERS ----------
ATOM_TYPES = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H"]
HYBRIDIZATION_TYPES = [
    rdchem.HybridizationType.SP,
    rdchem.HybridizationType.SP2,
    rdchem.HybridizationType.SP3,
]
AA_LIST = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"
]
HYDROPHOBIC_AA = ["ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO"]
POLAR_AA = ["SER", "THR", "ASN", "GLN", "TYR", "CYS"]
POS_CHARGED_AA = ["LYS", "ARG", "HIS"]
NEG_CHARGED_AA = ["ASP", "GLU"]
VDW_RADII = {
    "H": 1.2, "C": 1.7, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98
}
ATOMIC_NUMBERS = {
    "H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, 
    "S": 16, "Cl": 17, "Br": 35, "I": 53
}


# ---------- FUNCTIONS ----------
def one_hot(x, allowable):
    return [int(x == s) for s in allowable]


def get_bonded_neighbors_same_residue(atom, residue):
    """Count bonded neighbors only within the same residue using element-specific cutoffs."""
    COVALENT_RADII = {
        'C': 0.77, 'N': 0.70, 'O': 0.66, 'S': 1.05, 'P': 1.10, 'H': 0.37
    }
    
    atom_elem = atom.element.strip()
    neighbors = 0
    
    for other_atom in residue.get_atoms():
        if other_atom == atom:
            continue
            
        other_elem = other_atom.element.strip()
        distance = np.linalg.norm(atom.coord - other_atom.coord)
        
        # Bond distance = sum of covalent radii + tolerance
        bond_distance = COVALENT_RADII.get(atom_elem, 0.8) + \
                       COVALENT_RADII.get(other_elem, 0.8) + 0.3
        
        if distance <= bond_distance:
            neighbors += 1
            
    return neighbors


def is_donor(element, residue_name):
    """Heuristic H-bond donor check"""
    return element in ["N", "O"] and residue_name not in NEG_CHARGED_AA


def is_acceptor(element, residue_name):
    """Heuristic H-bond acceptor check"""
    return element in ["O", "N"] and residue_name not in POS_CHARGED_AA


def get_ligand_features(ligand_path):
    """Extracts per-atom and bond features from a ligand SDF file."""
    suppl = Chem.SDMolSupplier(ligand_path, removeHs=False)
    if len(suppl) == 0:
        raise ValueError(f"SDF file is empty: {ligand_path}")
    
    mol = suppl[0]
    if mol is None:
        raise ValueError(f"Failed to read ligand: {ligand_path}")

    # Compute Gasteiger partial charges if missing
    if not mol.GetAtomWithIdx(0).HasProp('_GasteigerCharge'):
        AllChem.ComputeGasteigerCharges(mol)

    conf = mol.GetConformer()
    coords = conf.GetPositions()

    atom_features = []
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        hybrid = atom.GetHybridization()
        vdw_radius = VDW_RADII.get(symbol, 1.5)

        try:
            charge = float(atom.GetProp('_GasteigerCharge'))
        except:
            charge = 0.0

        atom_features.append([
            *one_hot(symbol, ATOM_TYPES),       # atom type (one-hot)
            atom.GetAtomicNum(),                # atomic number
            atom.GetTotalNumHs(),               # attached hydrogens
            atom.GetDegree(),                   # degree (number of bonded neighbors)
            int(atom.GetIsAromatic()),          # aromaticity
            *one_hot(hybrid, HYBRIDIZATION_TYPES), # hybridization type
            atom.GetFormalCharge(),             # formal charge
            charge,                             # Gasteiger partial charge
            int(atom.IsInRing()),               # ring membership (1/0)
            atom.GetMass(),                     # atomic mass
            vdw_radius,                         # Van der Waals radius
            len(atom.GetNeighbors())            # number of bonded neighbors
        ])

    atom_features = torch.tensor(atom_features, dtype=torch.float)
    coords = torch.tensor(coords, dtype=torch.float)

    # Bond features
    edge_index = []
    bond_features = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_type = bond.GetBondTypeAsDouble()
        edge_index += [(i, j), (j, i)]
        bond_features += [[bond_type]] * 2

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(bond_features, dtype=torch.float)

    return coords, atom_features, edge_index, edge_attr


def get_bonded_neighbors_rdkit(atom_idx, mol):
    """Use RDKit to get actual bonded neighbors if protein converted to RDKit mol."""
    if mol is None:
        return 0
    atom = mol.GetAtomWithIdx(atom_idx)
    return atom.GetDegree()


def get_pocket_features(pocket_path, compute_dssp=True):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pocket", pocket_path)
    model = structure[0]

    # Try DSSP for secondary structure and SASA
    dssp = None
    if compute_dssp:
        try:
            dssp = DSSP(model, pocket_path)
        except Exception:
            print(f"⚠️ DSSP failed for {pocket_path}, skipping secondary structure.")

    atom_coords, atom_features = [], []

    for chain in model:
        for residue in chain:
            if not is_aa(residue, standard=True):
                continue
            resname = residue.get_resname()

            # Secondary structure (H=helix, E=sheet, others=coil)
            ss = "C"
            rsa = 0.0
            if dssp:
                key = (chain.id, residue.id)
                if key in dssp:
                    ss_code = dssp[key][2]
                    ss = "H" if ss_code == "H" else "E" if ss_code == "E" else "C"
                    rsa = dssp[key][3]  # relative SASA

            for atom in residue.get_atoms():
                elem = atom.element.strip().capitalize()
                if elem not in ATOM_TYPES:
                    continue

                coord = atom.coord
                atom_coords.append(coord)

                # Feature vector
                atom_features.append([
                    *one_hot(elem, ATOM_TYPES),               # atom type
                    *one_hot(resname, AA_LIST),               # residue identity
                    ATOMIC_NUMBERS.get(elem, 0),              # atomic number
                    # *one_hot(HybridizationType.SP3, HYBRIDIZATION_TYPES), # Skip, redundant with other features
                    int(elem in ["C", "N"] and resname in ["PHE", "TYR", "TRP", "HIS"]),  # aromatic flag
                    int(is_donor(elem, resname)),              # donor
                    int(is_acceptor(elem, resname)),           # acceptor
                    int(atom.get_name() in ["N", "CA", "C", "O"]),  # backbone atom
                    *one_hot(ss, ["H", "E", "C"]),             # secondary structure code
                    rsa,                                       # relative SASA
                    get_bonded_neighbors_same_residue(atom, residue),                          # degree (bonded neighbors)
                    int(resname in POLAR_AA),                  # polar group membership
                    int(resname in HYDROPHOBIC_AA),            # hydrophobic
                    int(resname in POS_CHARGED_AA),            # positively charged residue
                    int(resname in NEG_CHARGED_AA),            # negatively charged residue
                ])

    if len(atom_coords) == 0:
        raise ValueError(f"No valid atoms found in protein structure: {pocket_path}")
    
    atom_coords = torch.tensor(np.array(atom_coords), dtype=torch.float)
    atom_features = torch.tensor(np.array(atom_features), dtype=torch.float)

    return atom_coords, atom_features


def build_complex_graph(prot_coords, lig_coords):
    """Build protein-ligand interaction edges based on distance cutoff."""
    if len(prot_coords) == 0 or len(lig_coords) == 0:
        return torch.empty((2, 0), dtype=torch.long)
    
    # Pairwise distances
    dists = cdist(prot_coords, lig_coords)
    contacts = np.argwhere(dists < CONTACT_CUTOFF)
    if len(contacts) == 0:
        return torch.empty((2, 0), dtype=torch.long)

    # Convert to edge_index (protein_i, ligand_j)
    # Note: This represents bipartite edges between protein and ligand nodes
    edge_index = torch.tensor(contacts, dtype=torch.long).t().contiguous()
    return edge_index


# ---------- MAIN PIPELINE ----------
def process_complex(pdb_id, pocket_path, ligand_path, out_dir=OUT_DIR):
    """Process a protein-ligand complex into a PyTorch Geometric data object."""
    try:
        # Check if input files exist
        if not os.path.exists(pocket_path):
            raise FileNotFoundError(f"Protein file not found: {pocket_path}")
        if not os.path.exists(ligand_path):
            raise FileNotFoundError(f"Ligand file not found: {ligand_path}")
        
        lig_coords, lig_features, lig_edges, lig_edge_attr = get_ligand_features(ligand_path)
        prot_coords, prot_features = get_pocket_features(pocket_path)

        complex_edges = build_complex_graph(prot_coords, lig_coords)

        data = Data(
            protein_pos=prot_coords,
            protein_x=prot_features,
            ligand_pos=lig_coords,
            ligand_x=lig_features,
            ligand_edge_index=lig_edges,
            ligand_edge_attr=lig_edge_attr,
            complex_edge_index=complex_edges,
            pdb_id=pdb_id
        )

        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, f"{pdb_id}.pt")
        # torch.save(data, output_path)
        print(f"✅ Saved {pdb_id}.pt with {prot_coords.shape[0]} protein atoms and {lig_coords.shape[0]} ligand atoms")
        return data
        
    except Exception as e:
        print(f"❌ Error processing {pdb_id}: {str(e)}")
        raise


# ---------- EXAMPLE ----------
if __name__ == "__main__":
    process_complex("6r8o", pocket_pdb, ligand_sdf)
