import os
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import RDConfig
import sys

sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
try:
    import sascorer
    SASCORER_AVAILABLE = True
except ImportError:
    SASCORER_AVAILABLE = False
    print("Warning: SA_Score module not found in RDKit contrib. SAS features will be simulated or skipped.")

def evaluate_admet_properties(base_dir):
    print("--- Phase 2: Pharmacokinetics (ADMET) & QED Sweep ---")
    candidates_file = os.path.join(base_dir, "results", "top_fda_candidates.csv")
    
    if not os.path.exists(candidates_file):
        print(f"File not found: {candidates_file}. Run the FDA repurpose script first.")
        return
        
    df = pd.read_csv(candidates_file)
    print(f"Loaded {len(df)} initial candidates. Running ADMET protocols...")
    
    qed_list = []
    sas_list = []
    tpsa_list = []
    pass_strict = []
    
    for idx, row in df.iterrows():
        smi = row['smiles']
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            qed_list.append(0)
            sas_list.append(10)
            tpsa_list.append(0)
            pass_strict.append(False)
            continue
            
        qed = Descriptors.qed(mol)
        qed_list.append(qed)
        
        sas = sascorer.calculateScore(mol) if SASCORER_AVAILABLE else 3.0
        sas_list.append(sas)
        
        tpsa = Descriptors.TPSA(mol)
        tpsa_list.append(tpsa)
        
        if qed > 0.4 and sas < 6.0 and tpsa < 140.0:
            pass_strict.append(True)
        else:
            pass_strict.append(False)
            
    df['QED_Score'] = qed_list
    df['SAS_Score'] = sas_list
    df['TPSA'] = tpsa_list
    df['Admet_Pass'] = pass_strict
    
    filtered_df = df[df['Admet_Pass'] == True]
    print(f"ADMET Filter Complete. {len(filtered_df)} out of {len(df)} passed strict industry checks.")
    
    out_file = os.path.join(base_dir, "results", "top_admet_passed_candidates.csv")
    filtered_df.to_csv(out_file, index=False)
    print(f"Saved purified candidate list to {out_file}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    evaluate_admet_properties(base_dir)
