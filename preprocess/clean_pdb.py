"""
Cleans a PDB file by removing non-protein atoms and prepending a CRYST1 line.
Usage: python clean_pdb.py input.pdb output.pdb
"""

import sys
from Bio.PDB import PDBParser, PDBIO, Select


class ProteinSelect(Select):
    """Select only protein atoms (no water, no hetero atoms)."""
    def accept_residue(self, residue):
        hetfield, resseq, icode = residue.id
        # Keep only standard amino acids
        if hetfield.strip():  # skips HETATM residues (waters, ligands, ions)
            return False
        return True


if "__main__" == __name__:
    if len(sys.argv) < 3:
        print("Usage: python clean_pdb.py input.pdb output.pdb")
        sys.exit(1)

    inp = sys.argv[1]
    out = sys.argv[2]

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("structure", inp)

    io = PDBIO()
    io.set_structure(structure)

    # Write only protein residues
    io.save(out, select=ProteinSelect())

    # Prepend the CRYST1 line
    with open(out, "r") as f:
        pdb_content = f.read()

    cryst1_line = "CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1\n"

    with open(out, "w") as f:
        f.write(cryst1_line + pdb_content)

    print(f"Cleaned PDB written to {out}")
