import os, sys, json, pickle, torch
import numpy as np
from typing import List, Dict, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# Add project dir to path
sys.path.append(os.getcwd())

# Imports moved inside functions to speed up initial API startup
# from adr_networks import MultiModalLateFusionNet, DEVICE
# from adr_datasets import smiles_to_pyg_graph, stub_pyg_graph, smiles_to_descriptor_vector, PATIENT_FEATURE_COLS, PGX_FEATURE_COLS
# from adr_engine import generate_clinical_report

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# RDKit for SVG rendering
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D
import base64

app = FastAPI(title="Precision Pharmacovigilance API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and artifacts
model = None
builder = None
target_names = []
thresholds = None
NAME_TO_SMILES = {}
DRUG_LIST = []

class PatientInput(BaseModel):
    age: float
    weight: float
    sex: int # 1 for Male, 2 for Female (matches NHANES)
    bmi: Optional[float] = 25.0
    systolic_bp: Optional[float] = 120.0
    diastolic_bp: Optional[float] = 80.0
    fasting_glucose: Optional[float] = 90.0
    total_cholesterol: Optional[float] = 180.0
    hdl: Optional[float] = 50.0
    ldl: Optional[float] = 100.0
    triglycerides: Optional[float] = 120.0
    crp: Optional[float] = 1.0
    glycohemoglobin: Optional[float] = 5.5
    insulin: Optional[float] = 10.0
    diabetes_diagnosis: Optional[int] = 0
    hypertension_diagnosis: Optional[int] = 0
    ever_smoked: Optional[int] = 0
    alcohol_freq: Optional[int] = 0
    alcohol_amount: Optional[int] = 0
    sleep_hours: Optional[float] = 7.0
    vigorous_activity: Optional[int] = 0
    prescription_count: Optional[float] = 1.0

class PredictRequest(BaseModel):
    patient: PatientInput
    patient_name: str = "Unknown Patient"
    drug_smiles: str
    drug_key: str = "Unknown Drug"
    pgx_gene_count: float = 0.0
    pgx_variant_count: float = 0.0
    history_terms: List[str] = []

@app.on_event("startup")
def load_artifacts():
    global model, builder, target_names, thresholds, NAME_TO_SMILES, DRUG_LIST
    from adr_networks import MultiModalLateFusionNet
    import pandas as pd
    
    output_dir = "final_output"
    data_dir = "outputs"
    
    # Load builder
    builder_path = os.path.join(output_dir, "dataset_builder.pkl")
    if not os.path.exists(builder_path):
        raise RuntimeError(f"Dataset builder not found at {builder_path}")
    with open(builder_path, "rb") as f:
        builder = pickle.load(f)
    
    # Load target names
    with open(os.path.join(output_dir, "target_names.json"), "r") as f:
        target_names = json.load(f)
        
    # Load thresholds
    thresholds = np.load(os.path.join(output_dir, "thresholds.npy"))
    
    # Load model
    checkpoint = torch.load(os.path.join(output_dir, "multimodal_adr_model.pt"), map_location=DEVICE)
    model_kwargs = checkpoint["cfg"]["model_kwargs"]
    model = MultiModalLateFusionNet(**model_kwargs).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    
    # Load drug mapping for auto-population
    drug_master_path = os.path.join(data_dir, "drug_master.csv")
    if os.path.exists(drug_master_path):
        try:
            df_drugs = pd.read_csv(drug_master_path)
            # Use final_smiles as the source of truth
            for _, row in df_drugs.iterrows():
                smiles = str(row.get('final_smiles', ''))
                if not smiles or smiles == 'nan':
                    continue
                
                # Map canonical name
                name = str(row.get('drug_canonical_name', '')).strip()
                if name:
                    NAME_TO_SMILES[name.lower()] = smiles
                    if name not in DRUG_LIST:
                        DRUG_LIST.append(name)
                
                # Map aliases
                aliases = str(row.get('alias_string', ''))
                if aliases and aliases != 'nan':
                    for alias in aliases.split('|'):
                        alias = alias.strip()
                        if alias:
                            NAME_TO_SMILES[alias.lower()] = smiles
                            if alias not in DRUG_LIST:
                                DRUG_LIST.append(alias)
            
            DRUG_LIST.sort()
            print(f"[OK] Loaded {len(DRUG_LIST)} drug names for auto-population")
        except Exception as e:
            print(f"[WARN] Failed to load drug_master.csv: {e}")
    else:
        print(f"[WARN] drug_master.csv not found at {drug_master_path}")

    print("[OK] Model and artifacts loaded")

@app.get("/metadata")
def get_metadata():
    from adr_datasets import PATIENT_FEATURE_COLS, PGX_FEATURE_COLS
    return {
        "target_adrs": target_names[:-1], # all but is_serious
        "patient_features": PATIENT_FEATURE_COLS,
        "pgx_features": PGX_FEATURE_COLS
    }

@app.get("/drugs")
def get_drugs():
    return {"drugs": DRUG_LIST}

@app.get("/drug_lookup")
def drug_lookup(name: str):
    smiles = NAME_TO_SMILES.get(name.lower())
    if not smiles:
        raise HTTPException(status_code=404, detail="Drug not found")
    return {"name": name, "smiles": smiles}

# Canonicalized lookup for robust matching
DRUG_LOOKUP = {
    Chem.MolToSmiles(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")): "Aspirin",
    Chem.MolToSmiles(Chem.MolFromSmiles("CC(=O)CC(c1ccccc1)c2c(O)c3ccccc3oc2=O")): "Warfarin",
    Chem.MolToSmiles(Chem.MolFromSmiles("C[n+]1ccc(cc1)c2cc[n+](C)cc2")): "Paraquat",
    Chem.MolToSmiles(Chem.MolFromSmiles("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")): "Caffeine",
    Chem.MolToSmiles(Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O")): "Ibuprofen"
}

@app.get("/molecule")
def get_molecule(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        raise HTTPException(status_code=400, detail="Invalid SMILES")
    
    # Standardize SMILES for lookup
    can_smiles = Chem.MolToSmiles(mol)
    detected_name = DRUG_LOOKUP.get(can_smiles, None)
    
    print(f"DEBUG: Molecule request for {smiles} -> Detected: {detected_name}")
    
    drawer = rdMolDraw2D.MolDraw2DSVG(400, 400)
    options = drawer.drawOptions()
    options.clearBackground = False 
    options.backgroundColour = (0,0,0,0)
    options.bondLineWidth = 2
    options.fixedFontSize = 14
    
    # Robustly set colors to white for dark background
    options.useBWAtomPalette()
    for i in range(118): # update all possible atoms
        options.updateAtomPalette({i: (1, 1, 1)})
    
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    
    # Handle both single and double quotes for width/height replacement
    svg = svg.replace("width='400px'", "width='100%'").replace("height='400px'", "height='100%'")
    svg = svg.replace('width="400px"', 'width="100%"').replace('height="400px"', 'height="100%"')
    
    if '<?xml' in svg:
        svg = svg[svg.find('<svg'):]
        
    return {"svg": svg, "detected_name": detected_name}

@app.post("/predict")
def predict(req: PredictRequest):
    global model, builder, target_names, thresholds
    
    if model is None or builder is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # 1. Prepare Patient Data
    # Map input to the 22 features expected by the builder
    # Note: Builder's PATIENT_FEATURE_COLS = ["patient_age", "patient_weight", "patient_sex_num", ...]
    # NHANES sex mapping: Male=0, Female=1
    patient_dict = req.patient.dict()
    patient_vec = []
    
    # Mapping request fields to builder's column names
    mapping = {
        "patient_age": patient_dict["age"],
        "patient_weight": patient_dict["weight"],
        "patient_sex_num": 0 if patient_dict["sex"] == 1 else 1,
        "bmi": patient_dict["bmi"],
        "systolic_bp": patient_dict["systolic_bp"],
        "diastolic_bp": patient_dict["diastolic_bp"],
        "fasting_glucose": patient_dict["fasting_glucose"],
        "total_cholesterol": patient_dict["total_cholesterol"],
        "hdl": patient_dict["hdl"],
        "ldl": patient_dict["ldl"],
        "triglycerides": patient_dict["triglycerides"],
        "crp": patient_dict["crp"],
        "glycohemoglobin": patient_dict["glycohemoglobin"],
        "insulin": patient_dict["insulin"],
        "diabetes_diagnosis": patient_dict["diabetes_diagnosis"],
        "hypertension_diagnosis": patient_dict["hypertension_diagnosis"],
        "ever_smoked": patient_dict["ever_smoked"],
        "alcohol_freq": patient_dict["alcohol_freq"],
        "alcohol_amount": patient_dict["alcohol_amount"],
        "sleep_hours": patient_dict["sleep_hours"],
        "vigorous_activity": patient_dict["vigorous_activity"],
        "prescription_count": patient_dict["prescription_count"]
    }
    
    # Use builder's transform logic
    # builder._patient_cols might be in a different order, let's follow its order
    raw_patient_vals = []
    for col in builder._patient_cols:
        raw_patient_vals.append(mapping.get(col, 0.0))
        
    patient_tensor = torch.from_numpy(builder._transform_patient(np.array([raw_patient_vals]))).to(DEVICE)

    # 2. Prepare PGx Data
    pgx_vec = [req.pgx_gene_count, req.pgx_variant_count]
    pgx_tensor = torch.from_numpy(builder._transform_pgx(np.array([pgx_vec]))).to(DEVICE)

    # 3. Prepare Drug Data
    from adr_datasets import smiles_to_pyg_graph, stub_pyg_graph, smiles_to_descriptor_vector
    drug_graph = smiles_to_pyg_graph(req.drug_smiles) or stub_pyg_graph()
    # Batch the graph
    from torch_geometric.data import Batch as PyGBatch
    graph_batch = PyGBatch.from_data_list([drug_graph]).to(DEVICE)
    drug_desc = torch.from_numpy(smiles_to_descriptor_vector(req.drug_smiles)).unsqueeze(0).to(DEVICE)

    # 4. Prepare FAERS sequence
    vocab = builder.make_dataset("train")._vocab
    token_ids = [vocab.get(t, 0) for t in req.history_terms[:builder.max_seq_len]]
    if not token_ids:
        token_ids = [0]
    faers_tok = torch.tensor([token_ids], dtype=torch.long).to(DEVICE)
    seq_lens = torch.tensor([len(token_ids)], dtype=torch.long).to(DEVICE)

    # 5. Run Inference (MC Dropout)
    batch = {
        "patient": patient_tensor,
        "pgx": pgx_tensor,
        "drug_graph": graph_batch,
        "drug_desc": drug_desc,
        "faers_tok": faers_tok,
        "seq_lens": seq_lens
    }
    
    with torch.no_grad():
        adr_mean, adr_std, ser_mean, ser_std = model.mc_dropout_predict(batch, n_samples=20)

    # 6. Format Response
    adr_probs = {}
    adr_uncerts = {}
    thresh_dict = {}
    
    for i, name in enumerate(target_names[:-1]):
        adr_probs[name] = float(adr_mean[0, i])
        adr_uncerts[name] = float(adr_std[0, i])
        thresh_dict[name] = float(thresholds[i])
        
    seriousness_prob = float(ser_mean[0])
    
    # Generate report
    from adr_engine import generate_clinical_report
    report = generate_clinical_report(
        patient_features={
            "Patient Name": req.patient_name,
            **{k: str(v) for k, v in mapping.items() if k in ["patient_age", "patient_weight", "bmi", "systolic_bp"]}
        },
        drug_name=req.drug_key,
        adr_probabilities=adr_probs,
        seriousness_prob=seriousness_prob,
        thresholds=thresh_dict,
        adr_uncertainties=adr_uncerts,
        output_dir="adr_output"
    )

    return {
        "adr_probabilities": adr_probs,
        "adr_uncertainties": adr_uncerts,
        "seriousness_prob": seriousness_prob,
        "seriousness_uncertainty": float(ser_std[0]),
        "report": report
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
