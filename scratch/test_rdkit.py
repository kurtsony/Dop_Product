from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

def get_svg(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return None
    drawer = rdMolDraw2D.MolDraw2DSVG(400, 400)
    options = drawer.drawOptions()
    # Let's try to set it to white
    # options.symbolColour = (1, 1, 1, 1) # This might not work as expected
    
    # Newer RDKit way to set all atom/bond colors to white
    for i in range(100): # Just a range for standard atomic numbers
        options.updateAtomPalette({i: (1, 1, 1)})
    
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    return svg

print(get_svg("CC(=O)Oc1ccccc1C(=O)O")[:200])
