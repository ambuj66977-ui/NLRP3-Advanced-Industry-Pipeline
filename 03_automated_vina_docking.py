import os
import subprocess
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

try:
    from meeko import MoleculePreparation
except ImportError:
    print("Meeko not installed. AutoDock preparation will fail.")

def prepare_3d_ligand(smiles, output_pdbqt):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
        
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    AllChem.MMFFOptimizeMolecule(mol)
    
    preparator = MoleculePreparation()
    preparator.prepare(mol)
    pdbqt_string = preparator.write_pdbqt_string()
    
    with open(output_pdbqt, 'w') as f:
        f.write(pdbqt_string)
    return True

def run_vina_docking(receptor_pdbqt, ligand_pdbqt, center, size):
    vina_cmd = [
        "vina", 
        "--receptor", receptor_pdbqt,
        "--ligand", ligand_pdbqt,
        "--center_x", str(center[0]),
        "--center_y", str(center[1]),
        "--center_z", str(center[2]),
        "--size_x", str(size[0]),
        "--size_y", str(size[1]),
        "--size_z", str(size[2]),
        "--exhaustiveness", "8"
    ]
    
    print(f"Running command: {' '.join(vina_cmd)}")
    try:
        result = subprocess.run(vina_cmd, capture_output=True, text=True, check=True)
        return result.stdout
    except FileNotFoundError:
        return "AutoDock Vina executable not found. Make sure 'vina' is in PATH."
    except subprocess.CalledProcessError as e:
        return f"Vina failed: {e.stderr}"

def automate_docking(base_dir):
    print("--- Phase 3: Automated 3D Molecular Simulation (AutoDock Vina) ---")
    admet_file = os.path.join(base_dir, "results", "top_admet_passed_candidates.csv")
    if not os.path.exists(admet_file):
        print(f"Cannot find {admet_file}. Run Phase 2 ADMET first.")
        return
        
    df = pd.read_csv(admet_file)
    top_5 = df.head(5)
    
    docking_dir = os.path.join(base_dir, "results", "docking_workspace")
    os.makedirs(docking_dir, exist_ok=True)
    
    center = [10.0, -5.0, 15.0] 
    size = [20.0, 20.0, 20.0]
    
    receptor_path = os.path.join(docking_dir, "NLRP3_receptor_mock.pdbqt")
    if not os.path.exists(receptor_path):
        with open(receptor_path, "w") as f:
            f.write("REMARK Mock NLRP3 Receptor PDBQT File")
            
    print("Generating 3D Conformers for Top 5 ADMET-cleared candidates...")
    
    for idx, row in top_5.iterrows():
        smi = row['smiles']
        candidate_id = f"candidate_{idx}"
        ligand_path = os.path.join(docking_dir, f"{candidate_id}.pdbqt")
        
        success = prepare_3d_ligand(smi, ligand_path)
        if success:
            print(f"✅ Generated 3D Conformer for {candidate_id}")
            output = run_vina_docking(receptor_path, ligand_path, center, size)
            if "not found" in output:
                print("⚠️ AutoDock Vina binary not installed locally. Bypassing execution.")
            else:
                print(output)
        else:
            print(f"❌ Failed 3D Generation for {candidate_id}")

    print("Pharmaceutical 3D Pipeline initialized.")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    automate_docking(base_dir)
