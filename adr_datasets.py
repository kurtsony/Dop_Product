"""
adr_datasets.py — PyTorch Dataset classes, molecular graph construction, and
multi-modal DataLoader logic for the Late-Fusion Cross-Modal Attention ADR system.

Modality mapping
────────────────
  Modality A  │  Drug SMILES/Structure   │  drug_master.csv
  Modality B  │  Patient (NHANES)        │  patient_master.csv
  Modality C  │  PGx / SNP-CNV          │  pgx_summary.csv
  Modality D  │  FAERS/EHR sequences    │  faers_case_master.csv + faers_pair_master.csv

NOT runnable directly — imported by main.ipynb.
"""

from __future__ import annotations

import os
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

warnings.filterwarnings("ignore")

# ── Optional heavy deps ────────────────────────────────────────────────────────
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    warnings.warn("RDKit not found – molecular graphs will be zero-padded stubs.")

try:
    import torch_geometric as pyg
    from torch_geometric.data import Data as PyGData, Batch as PyGBatch
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False
    warnings.warn(
        "PyTorch Geometric not found – GNN modality will fall back to "
        "a pre-computed descriptor vector (MolWt, LogP, TPSA …)."
    )


# ══════════════════════════════════════════════════════════════════════════════
# 1.  CONSTANTS & COLUMN REGISTRIES
# ══════════════════════════════════════════════════════════════════════════════

# NHANES column rename map (raw survey name → friendly name)
NHANES_COL_MAP: Dict[str, str] = {
    "BMX_J_BMXBMI": "bmi",
    "BMX_J_BMXWT": "weight_kg",
    "BMX_J_BMXHT": "height_cm",
    "BMX_J_BMXWAIST": "waist_cm",
    "BPX_J_BPXSY1": "systolic_bp",
    "BPX_J_BPXDI1": "diastolic_bp",
    "GLU_J_LBXGLU": "fasting_glucose",
    "TCHOL_J_LBXTC": "total_cholesterol",
    "HDL_J_LBDHDD": "hdl",
    "TRIGLY_J_LBDLDL": "ldl",
    "TRIGLY_J_LBXTR": "triglycerides",
    "HSCRP_J_LBXHSCRP": "crp",
    "GHB_J_LBXGH": "glycohemoglobin",
    "INS_J_LBXIN": "insulin",
    "DIQ_J_DIQ010": "diabetes_diagnosis",
    "BPQ_J_BPQ020": "hypertension_diagnosis",
    "SMQ_J_SMQ020": "ever_smoked",
    "ALQ_J_ALQ111": "alcohol_freq",
    "ALQ_J_ALQ121": "alcohol_amount",
    "SLQ_J_SLD012": "sleep_hours",
    "PAQ_J_PAQ605": "vigorous_activity",
    "RIDAGEYR": "age",
    "RIAGENDR": "sex",
    "RXQ_RX_J_RXDCOUNT": "prescription_count",
}

# Lab/clinical measurement columns — NOT subject to survey-refusal-code nulling
NHANES_LAB_COLS = frozenset({
    "fasting_glucose", "total_cholesterol", "hdl", "ldl", "triglycerides",
    "crp", "glycohemoglobin", "insulin", "bmi", "weight_kg", "height_cm",
    "waist_cm", "systolic_bp", "diastolic_bp", "sleep_hours", "prescription_count",
})

PATIENT_FEATURE_COLS: List[str] = [
    "patient_age", "patient_weight", "patient_sex_num",
    "bmi", "systolic_bp", "diastolic_bp", "fasting_glucose",
    "total_cholesterol", "hdl", "ldl", "triglycerides", "crp",
    "glycohemoglobin", "insulin", "diabetes_diagnosis", "hypertension_diagnosis",
    "ever_smoked", "alcohol_freq", "alcohol_amount", "sleep_hours",
    "vigorous_activity", "prescription_count",
]

PGX_FEATURE_COLS: List[str] = ["pgx_gene_count", "pgx_variant_count"]

RDKIT_DESC_COLS: List[str] = [
    "MolWt", "MolLogP", "NumHDonors", "NumHAcceptors", "TPSA",
    "NumRotatableBonds", "NumAromaticRings", "FractionCSP3",
    "HeavyAtomCount", "RingCount",
]

SERIOUS_COLS: List[str] = [
    "serious", "seriousnessdeath", "seriousnesshospitalization",
    "seriousnesslifethreatening", "seriousnessdisability",
]

BANNED_REACTIONS = frozenset({
    "Off label use", "Drug ineffective", "Intentional product use issue",
    "Product use issue", "Condition aggravated", "Exposure during pregnancy",
    "Prescribed overdose", "Drug hypersensitivity",
    "Product use in unapproved indication",
    "Maternal exposure during pregnancy",
    "General physical health deterioration",
    "Drug intolerance", "Infusion related reaction",
    "Wound", "Impaired healing", "Pain",
    "Dizziness", "Malaise"
})

# Atom features used in molecular graph construction
ATOM_FEATURE_DIM = 9  # see _atom_features()


# ══════════════════════════════════════════════════════════════════════════════
# 2.  MOLECULAR GRAPH CONSTRUCTION (Modality A)
# ══════════════════════════════════════════════════════════════════════════════

def _atom_features(atom) -> List[float]:
    """
    9-dimensional atom feature vector:
      [atomic_num_norm, degree, formal_charge, num_Hs,
       is_aromatic, is_in_ring, hybridization_SP, hybridization_SP2, hybridization_SP3]
    """
    from rdkit.Chem import rdchem
    hyb = atom.GetHybridization()
    return [
        atom.GetAtomicNum() / 100.0,
        atom.GetDegree() / 6.0,
        atom.GetFormalCharge() / 4.0,
        atom.GetTotalNumHs() / 4.0,
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        float(hyb == rdchem.HybridizationType.SP),
        float(hyb == rdchem.HybridizationType.SP2),
        float(hyb == rdchem.HybridizationType.SP3),
    ]


def smiles_to_pyg_graph(smiles: str) -> Optional["PyGData"]:
    """
    Convert a SMILES string to a PyTorch Geometric Data object.

    Returns None when SMILES is invalid or PyG / RDKit is unavailable.
    The caller should replace None with a stub zero-graph.

    Node features  : ATOM_FEATURE_DIM float values per atom
    Edge features  : bond-type one-hot [SINGLE, DOUBLE, TRIPLE, AROMATIC]
    Edge index     : COO format, bidirectional
    """
    if not RDKIT_AVAILABLE or not PYG_AVAILABLE:
        return None
    if not smiles or smiles in ("nan", "None", "none", "0", ""):
        return None
    try:
        from rdkit.Chem import rdchem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Node features
        x = torch.tensor(
            [_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float
        )  # [N, ATOM_FEATURE_DIM]

        # Edge index + edge features
        rows, cols, edge_feats = [], [], []
        bond_type_map = {
            rdchem.BondType.SINGLE:    [1, 0, 0, 0],
            rdchem.BondType.DOUBLE:    [0, 1, 0, 0],
            rdchem.BondType.TRIPLE:    [0, 0, 1, 0],
            rdchem.BondType.AROMATIC:  [0, 0, 0, 1],
        }
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bt = bond_type_map.get(bond.GetBondType(), [0, 0, 0, 0])
            for src, dst in [(i, j), (j, i)]:  # bidirectional
                rows.append(src)
                cols.append(dst)
                edge_feats.append(bt)

        edge_index = torch.tensor([rows, cols], dtype=torch.long)
        edge_attr  = torch.tensor(edge_feats, dtype=torch.float)  # [E, 4]

        return PyGData(x=x, edge_index=edge_index, edge_attr=edge_attr)
    except Exception:
        return None


def stub_pyg_graph() -> Optional["PyGData"]:
    """Return a single-node zero-graph when SMILES parsing fails."""
    if not PYG_AVAILABLE:
        return None
    x = torch.zeros((1, ATOM_FEATURE_DIM), dtype=torch.float)
    edge_index = torch.zeros((2, 0), dtype=torch.long)
    edge_attr  = torch.zeros((0, 4), dtype=torch.float)
    return PyGData(x=x, edge_index=edge_index, edge_attr=edge_attr)


def smiles_to_descriptor_vector(smiles: str) -> np.ndarray:
    """
    Fallback when PyG is absent: return a 10-dimensional RDKit descriptor
    vector (MolWt, LogP, TPSA, …) normalised to [0, 1].
    """
    vec = np.zeros(len(RDKIT_DESC_COLS), dtype=np.float32)
    if not RDKIT_AVAILABLE or not smiles or smiles in ("nan", "None", "none", "0", ""):
        return vec
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return vec
        vec[0] = Descriptors.MolWt(mol) / 1000.0
        vec[1] = (Descriptors.MolLogP(mol) + 5) / 15.0
        vec[2] = Descriptors.NumHDonors(mol) / 10.0
        vec[3] = Descriptors.NumHAcceptors(mol) / 15.0
        vec[4] = Descriptors.TPSA(mol) / 200.0
        vec[5] = Descriptors.NumRotatableBonds(mol) / 20.0
        vec[6] = Descriptors.NumAromaticRings(mol) / 6.0
        vec[7] = Descriptors.FractionCSP3(mol)
        vec[8] = mol.GetNumHeavyAtoms() / 100.0
        vec[9] = Descriptors.RingCount(mol) / 8.0
    except Exception:
        pass
    return np.clip(vec, 0, 1)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  RAW DATA LOADERS
# ══════════════════════════════════════════════════════════════════════════════

def _load_patient_master(data_dir: str) -> pd.DataFrame:
    """Load and clean patient_master.csv (NHANES demographics + biomarkers)."""
    df = pd.read_csv(os.path.join(data_dir, "patient_master.csv"), low_memory=False)
    rename = {c: NHANES_COL_MAP.get(c, c) for c in df.columns}
    df = df.rename(columns=rename)
    for col in df.columns:
        if col == "SEQN":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if col not in NHANES_LAB_COLS:
            if df[col].isin([7, 9, 77, 99]).any() and df[col].max() <= 99:
                df.loc[df[col].isin([7, 9, 77, 99]), col] = np.nan
    return df


def _load_drug_master(data_dir: str) -> pd.DataFrame:
    """Load drug_master.csv — canonical names + SMILES + PubChem properties."""
    df = pd.read_csv(os.path.join(data_dir, "drug_master.csv"), low_memory=False)
    df["drug_key"] = df["drug_key"].astype(str).str.lower().str.strip()
    for col in ["pubchem_mw", "pubchem_xlogp", "pubchem_tpsa"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def _load_pgx_summary(data_dir: str) -> pd.DataFrame:
    """Load pgx_summary.csv — per-drug PGx gene/variant counts."""
    df = pd.read_csv(os.path.join(data_dir, "pgx_summary.csv"), low_memory=False)
    df["drug_key"] = df["drug_key"].astype(str).str.lower().str.strip()
    for col in PGX_FEATURE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def _load_faers_cases(data_dir: str) -> pd.DataFrame:
    """Load faers_case_master.csv — one row per pharmacovigilance report."""
    df = pd.read_csv(os.path.join(data_dir, "faers_case_master.csv"), low_memory=False)
    for col in SERIOUS_COLS:
        if col in df.columns:
            df[col] = (pd.to_numeric(df[col], errors="coerce") == 1).astype(int)
    df["patient_age"]    = pd.to_numeric(df.get("patient_age"),    errors="coerce")
    df["patient_weight"] = pd.to_numeric(df.get("patient_weight"), errors="coerce")
    # Derive drug_key if absent (faers_case_master may store it in drug_list)
    if "drug_key" not in df.columns:
        if "drug_list" in df.columns:
            # drug_list is a semicolon/comma-separated string; take the first entry
            df["drug_key"] = (
                df["drug_list"]
                .astype(str)
                .str.split(r"[;,]", n=1)
                .str[0]
                .str.lower()
                .str.strip()
            )
        else:
            df["drug_key"] = ""
    else:
        df["drug_key"] = df["drug_key"].astype(str).str.lower().str.strip()
    return df


def _load_faers_pairs(data_dir: str, sample_n: int = 500_000) -> pd.DataFrame:
    """Load (sampled) faers_pair_master.csv — drug × ADR-reaction pairs."""
    fp = os.path.join(data_dir, "faers_pair_master.csv")
    n_rows = sum(1 for _ in open(fp, encoding="utf-8", errors="ignore")) - 1
    if n_rows > sample_n:
        rng  = np.random.default_rng(42)
        skip = sorted(rng.choice(range(1, n_rows + 1),
                                 size=n_rows - sample_n, replace=False))
        df = pd.read_csv(fp, skiprows=skip, low_memory=False)
    else:
        df = pd.read_csv(fp, low_memory=False)
    # In _load_faers_pairs(), after reading the CSV:
    if "drug_characterization" in df.columns:
        df = df[df["drug_characterization"] == 1]  # 1 = suspect drug only
    df["drug_key"] = df["drug_key"].astype(str).str.lower().str.strip()
    # Normalise ADR column name: pairs file may use 'reaction_term' instead of
    # the canonical 'reaction_meddra_pt' expected by the rest of the pipeline.
    if "reaction_meddra_pt" not in df.columns and "reaction_term" in df.columns:
        df = df.rename(columns={"reaction_term": "reaction_meddra_pt"})
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4.  MULTI-MODAL DATASET BUILDER
# ══════════════════════════════════════════════════════════════════════════════

class MultiModalADRDatasetBuilder:
    """
    Orchestrates the full data pipeline:
      1. Load all four source tables.
      2. Pivot FAERS pairs → multi-hot ADR label matrix.
      3. KNN-impute NHANES lifestyle features onto FAERS cases.
      4. Look up PGx features from pgx_summary.
      5. Look up SMILES from drug_master.
      6. Build per-modality numpy arrays + label matrix.
      7. Fit imputers / scalers on train split only.

    After calling `.build()`, use `.make_dataset(split)` to obtain a
    `MultiModalADRDataset` for the requested split.
    """

    def __init__(
        self,
        data_dir: str = "outputs",
        top_k_adrs: int = 30,
        faers_sample_n: int = 500_000,
        test_size: float = 0.15,
        val_size: float = 0.15,
        seed: int = 42,
        max_faers_seq_len: int = 10,
    ):
        self.data_dir         = data_dir
        self.top_k_adrs       = top_k_adrs
        self.faers_sample_n   = faers_sample_n
        self.test_size        = test_size
        self.val_size         = val_size
        self.seed             = seed
        self.max_seq_len      = max_faers_seq_len

        # Filled by build()
        self.target_cols:   List[str] = []
        self.adr_cols:      List[str] = []
        self.patient_dim:   int = 0
        self.pgx_dim:       int = 0
        self.drug_desc_dim: int = len(RDKIT_DESC_COLS)

        self._splits: Dict = {}
        self._df_master: Optional[pd.DataFrame] = None
        self._smiles_col: Optional[pd.Series] = None
        self._faers_seq_col: Optional[List] = None

        self._patient_imputer: Optional[SimpleImputer] = None
        self._patient_scaler:  Optional[RobustScaler]  = None
        self._pgx_imputer:     Optional[SimpleImputer] = None

    # ── public entry-point ────────────────────────────────────────────────────

    def build(self) -> "MultiModalADRDatasetBuilder":
        """Run the full pipeline. Call once before make_dataset()."""
        print("=" * 68)
        print("  MultiModalADRDatasetBuilder.build()")
        print("=" * 68)

        df_patients = _load_patient_master(self.data_dir)
        df_drugs    = _load_drug_master(self.data_dir)
        df_pgx      = _load_pgx_summary(self.data_dir)
        df_cases    = _load_faers_cases(self.data_dir)
        df_pairs    = _load_faers_pairs(self.data_dir, self.faers_sample_n)

        print(f"[OK] Loaded | patients={len(df_patients):,} drugs={len(df_drugs):,} "
              f"pgx={len(df_pgx):,} cases={len(df_cases):,} pairs={len(df_pairs):,}")

        # ── 4.1  Build multi-hot ADR label matrix ─────────────────────────────
        df_pairs = df_pairs[~df_pairs["reaction_meddra_pt"].isin(BANNED_REACTIONS)]
        top_adrs = (
            df_pairs["reaction_meddra_pt"]
            .value_counts()
            .head(self.top_k_adrs)
            .index.tolist()
        )
        self.adr_cols = [r.replace(" ", "_").replace("/", "_") for r in top_adrs]
        adr_map = dict(zip(top_adrs, self.adr_cols))
        df_pairs["adr_col"] = df_pairs["reaction_meddra_pt"].map(adr_map)

        adr_pivot = (
            df_pairs.dropna(subset=["adr_col"])
            .assign(val=1)
            .pivot_table(index="report_id", columns="adr_col",
                         values="val", aggfunc="max", fill_value=0)
            .reset_index()
        )

        # ── 4.2  Merge cases + labels ─────────────────────────────────────────
        master = df_cases.merge(adr_pivot, on="report_id", how="inner")
        for col in self.adr_cols:
            if col not in master.columns:
                master[col] = 0

        # Composite seriousness label
        serious_components = [c for c in [
            "seriousnessdeath", "seriousnesshospitalization",
            "seriousnesslifethreatening", "seriousnessdisability"
        ] if c in master.columns]
        master["is_serious"] = (
            master[serious_components].max(axis=1).fillna(0).astype(int)
            if serious_components
            else master.get("serious", pd.Series(0, index=master.index)).fillna(0).astype(int)
        )
        self.target_cols = self.adr_cols + ["is_serious"]
        print(f"[OK] Labels  | {len(self.adr_cols)} ADRs + is_serious = {len(self.target_cols)} targets")

        # ── 4.3  Map sex ──────────────────────────────────────────────────────
        master["patient_age"]    = master["patient_age"].clip(0, 110).fillna(50)
        master["patient_weight"] = master["patient_weight"].clip(20, 300).fillna(70)
        master["patient_sex_num"] = master.get(
            "patient_sex", pd.Series(dtype=object)
        ).map({"1": 0, "2": 1, 1: 0, 2: 1}).fillna(0).astype(int)

        # ── 4.4  KNN-impute NHANES lifestyle features onto FAERS cases ────────
        master = self._impute_nhanes_onto_faers(master, df_patients)

        # ── 4.5  Attach PGx features ──────────────────────────────────────────
        master = master.merge(
            df_pgx[["drug_key"] + [c for c in PGX_FEATURE_COLS if c in df_pgx.columns]],
            on="drug_key", how="left"
        )
        for col in PGX_FEATURE_COLS:
            if col not in master.columns:
                master[col] = 0.0
            master[col] = pd.to_numeric(master[col], errors="coerce").fillna(0.0)

        # ── 4.6  Attach SMILES + descriptor fallback ──────────────────────────
        master = master.merge(
            df_drugs[["drug_key", "final_smiles"]],
            on="drug_key", how="left"
        )
        master["final_smiles"] = master["final_smiles"].fillna("")
        self._smiles_col = master["final_smiles"].tolist()

        # ── 4.7  Build FAERS temporal sequences (Modality D) ─────────────────
        self._faers_seq_col = self._build_faers_sequences(master, df_pairs)

        # ── 4.8  Identify patient feature columns ─────────────────────────────
        base_patient_cols = ["patient_age", "patient_weight", "patient_sex_num"]
        extra_nhanes = [
            c for c in master.columns
            if c in NHANES_LAB_COLS or c in set(NHANES_COL_MAP.values())
        ]
        self._patient_cols = list(dict.fromkeys(base_patient_cols + extra_nhanes))
        self._patient_cols = [c for c in self._patient_cols if c in master.columns]
        self.patient_dim   = len(self._patient_cols)
        self.pgx_dim       = len(PGX_FEATURE_COLS)

        # Ensure numeric
        for col in self._patient_cols + PGX_FEATURE_COLS:
            if col in master.columns:
                master[col] = pd.to_numeric(master[col], errors="coerce").fillna(0.0)

        self._df_master = master.reset_index(drop=True)
        print(f"[OK] Master  | {len(self._df_master):,} rows | "
              f"patient_dim={self.patient_dim} pgx_dim={self.pgx_dim}")

        # ── 4.9  Train/val/test splits ────────────────────────────────────────
        self._splits = self._make_splits()
        self._fit_preprocessors()
        print("[OK] MultiModalADRDatasetBuilder ready.\n")
        return self

    def make_dataset(self, split: str = "train") -> "MultiModalADRDataset":
        """Return a MultiModalADRDataset for 'train', 'val', or 'test'."""
        assert split in self._splits, f"Unknown split '{split}'"
        idx = self._splits[split]
        return MultiModalADRDataset(
            patient_X     = self._transform_patient(self._df_master.iloc[idx][self._patient_cols].values),
            pgx_X         = self._transform_pgx(self._df_master.iloc[idx][PGX_FEATURE_COLS].values),
            smiles_list   = [self._smiles_col[i] for i in idx],
            faers_seq     = [self._faers_seq_col[i] for i in idx],
            labels        = self._df_master.iloc[idx][self.target_cols].values.astype(np.float32),
            max_seq_len   = self.max_seq_len,
            use_pyg       = PYG_AVAILABLE and RDKIT_AVAILABLE,
            drug_desc_dim = self.drug_desc_dim,
        )

    # ── internal helpers ──────────────────────────────────────────────────────

    def _impute_nhanes_onto_faers(
        self, master: pd.DataFrame, df_patients: pd.DataFrame
    ) -> pd.DataFrame:
        """KNN-match each FAERS case to 5 closest NHANES patients, impute lifestyle features."""
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.preprocessing import StandardScaler

        nhanes_match_cols = ["age", "sex", "weight_kg"]
        nhanes_target_cols = [
            c for c in df_patients.select_dtypes(include=[np.number]).columns
            if c not in ["SEQN"] + nhanes_match_cols
        ]
        nhanes_target_cols = [c for c in nhanes_target_cols
                              if df_patients[c].notna().sum() > 100]

        nhanes_feats = df_patients[nhanes_match_cols].copy()
        nhanes_feats["sex"] = nhanes_feats["sex"].map({1: 0, 2: 1}).fillna(0)

        feat_imp = SimpleImputer(strategy="median")
        targ_imp = SimpleImputer(strategy="median")

        nhanes_X = feat_imp.fit_transform(nhanes_feats)
        nhanes_y = targ_imp.fit_transform(df_patients[nhanes_target_cols])

        scaler   = StandardScaler()
        nhanes_X_scaled = scaler.fit_transform(nhanes_X)

        knn = KNeighborsRegressor(n_neighbors=5, weights="distance", n_jobs=-1)
        knn.fit(nhanes_X_scaled, nhanes_y)

        faers_feats = master[["patient_age", "patient_sex_num", "patient_weight"]].copy()
        faers_imp   = SimpleImputer(strategy="median")
        faers_X     = scaler.transform(faers_imp.fit_transform(faers_feats))

        predicted   = knn.predict(faers_X)
        for i, col in enumerate(nhanes_target_cols):
            master[col] = predicted[:, i]

        print(f"  [OK] KNN-imputed {len(nhanes_target_cols)} NHANES lifestyle features")
        return master

    def _build_faers_sequences(
        self, master: pd.DataFrame, df_pairs: pd.DataFrame
    ) -> List[List[str]]:
        """
        For each FAERS report, collect the ordered list of reported ADR terms
        (excluding banned reactions) — used as the Bi-LSTM input sequence.
        """
        seq_map: Dict[str, List[str]] = (
            df_pairs[~df_pairs["reaction_meddra_pt"].isin(BANNED_REACTIONS)]
            .groupby("report_id")["reaction_meddra_pt"]
            .apply(list)
            .to_dict()
        )
        return [seq_map.get(rid, []) for rid in master["report_id"]]

    def _make_splits(self) -> Dict[str, np.ndarray]:
        from sklearn.model_selection import train_test_split
        strat = self._df_master["is_serious"].values
        n = len(self._df_master)
        idx_all = np.arange(n)
        idx_temp, idx_test = train_test_split(
            idx_all, test_size=self.test_size, random_state=self.seed, stratify=strat
        )
        idx_train, idx_val = train_test_split(
            idx_temp,
            test_size=self.val_size / (1 - self.test_size),
            random_state=self.seed,
            stratify=strat[idx_temp],
        )
        print(f"[OK] Splits  | train={len(idx_train):,} val={len(idx_val):,} test={len(idx_test):,}")
        return {"train": idx_train, "val": idx_val, "test": idx_test}

    def _fit_preprocessors(self):
        """Fit imputer + scaler on training split only."""
        idx_train = self._splits["train"]
        train_df  = self._df_master.iloc[idx_train]

        # Patient modality
        self._patient_imputer = SimpleImputer(strategy="median")
        self._patient_scaler  = RobustScaler()
        X_pat = self._patient_imputer.fit_transform(
            train_df[self._patient_cols].values.astype(np.float32)
        )
        self._patient_scaler.fit(X_pat)

        # PGx modality
        self._pgx_imputer = SimpleImputer(strategy="median")
        self._pgx_imputer.fit(train_df[PGX_FEATURE_COLS].values.astype(np.float32))

    def _transform_patient(self, X: np.ndarray) -> np.ndarray:
        X_imp = self._patient_imputer.transform(X.astype(np.float32))
        return self._patient_scaler.transform(X_imp).astype(np.float32)

    def _transform_pgx(self, X: np.ndarray) -> np.ndarray:
        return self._pgx_imputer.transform(X.astype(np.float32)).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# 5.  PYTORCH DATASET
# ══════════════════════════════════════════════════════════════════════════════

class MultiModalADRDataset(Dataset):
    """
    Returns a dict of modality tensors for a single sample:

      'patient'   : FloatTensor [patient_dim]          — Modality B
      'pgx'       : FloatTensor [pgx_dim]              — Modality C
      'drug_graph': PyGData | None                     — Modality A (GNN path)
      'drug_desc' : FloatTensor [drug_desc_dim]        — Modality A (fallback)
      'faers_seq' : FloatTensor [T, vocab_embed_dim]   — Modality D (Bi-LSTM)
      'seq_len'   : int                                — actual sequence length
      'labels'    : FloatTensor [n_targets]
    """

    # Shared ADR-term vocabulary (built lazily on first dataset instantiation)
    _vocab: Dict[str, int] = {}
    _vocab_size: int = 0

    def __init__(
        self,
        patient_X: np.ndarray,
        pgx_X: np.ndarray,
        smiles_list: List[str],
        faers_seq: List[List[str]],
        labels: np.ndarray,
        max_seq_len: int = 10,
        use_pyg: bool = True,
        drug_desc_dim: int = len(RDKIT_DESC_COLS),
    ):
        self.patient_X   = torch.from_numpy(patient_X)
        self.pgx_X       = torch.from_numpy(pgx_X)
        self.smiles_list = smiles_list
        self.faers_seq   = faers_seq
        self.labels      = torch.from_numpy(labels)
        self.max_seq_len = max_seq_len
        self.use_pyg     = use_pyg
        self.drug_desc_dim = drug_desc_dim

        # Build global vocabulary from this split's sequences
        MultiModalADRDataset._update_vocab(faers_seq)

    @classmethod
    def _update_vocab(cls, sequences: List[List[str]]):
        for seq in sequences:
            for term in seq:
                if term not in cls._vocab:
                    cls._vocab[term] = len(cls._vocab) + 1  # 0 = PAD
        cls._vocab_size = len(cls._vocab) + 1

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict:
        # Modality A — drug graph or descriptor vector
        smiles = self.smiles_list[idx]
        if self.use_pyg:
            graph = smiles_to_pyg_graph(smiles) or stub_pyg_graph()
        else:
            graph = None
        drug_desc = torch.from_numpy(smiles_to_descriptor_vector(smiles))

        # Modality D — FAERS term sequence as integer token ids
        terms = self.faers_seq[idx][: self.max_seq_len]
        token_ids = [MultiModalADRDataset._vocab.get(t, 0) for t in terms]
        seq_len = len(token_ids)

        return {
            "patient":    self.patient_X[idx],           # [patient_dim]
            "pgx":        self.pgx_X[idx],               # [pgx_dim]
            "drug_graph": graph,                         # PyGData | None
            "drug_desc":  drug_desc,                     # [drug_desc_dim]
            "faers_tok":  token_ids,                     # List[int]
            "seq_len":    seq_len,
            "labels":     self.labels[idx],              # [n_targets]
        }

    @property
    def vocab_size(self) -> int:
        return MultiModalADRDataset._vocab_size

    @property
    def n_targets(self) -> int:
        return self.labels.shape[1]


# ══════════════════════════════════════════════════════════════════════════════
# 6.  COLLATE FUNCTION & DATALOADER FACTORY
# ══════════════════════════════════════════════════════════════════════════════

def multimodal_collate_fn(batch: List[Dict]) -> Dict:
    """
    Custom collate that handles:
      • PyG graphs  → PyGBatch (or None)
      • FAERS token sequences → padded LongTensor [B, T_max]
      • All standard tensors  → stacked FloatTensor
    """
    # Standard dense tensors
    patient  = torch.stack([b["patient"]   for b in batch])
    pgx      = torch.stack([b["pgx"]       for b in batch])
    drug_desc = torch.stack([b["drug_desc"] for b in batch])
    labels   = torch.stack([b["labels"]    for b in batch])

    # PyG graph batch
    graphs = [b["drug_graph"] for b in batch]
    if PYG_AVAILABLE and graphs[0] is not None:
        graph_batch = PyGBatch.from_data_list(graphs)
    else:
        graph_batch = None

    # Pad FAERS token sequences
    seq_lens = [b["seq_len"] for b in batch]
    max_len  = max(max(seq_lens), 1)
    faers_padded = torch.zeros(len(batch), max_len, dtype=torch.long)
    for i, b in enumerate(batch):
        toks = b["faers_tok"]
        if toks:
            faers_padded[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)

    return {
        "patient":     patient,       # [B, patient_dim]
        "pgx":         pgx,           # [B, pgx_dim]
        "drug_graph":  graph_batch,   # PyGBatch | None
        "drug_desc":   drug_desc,     # [B, drug_desc_dim]
        "faers_tok":   faers_padded,  # [B, T_max]
        "seq_lens":    torch.tensor(seq_lens, dtype=torch.long),
        "labels":      labels,        # [B, n_targets]
    }


def make_dataloader(
    dataset: MultiModalADRDataset,
    batch_size: int = 256,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """Wrap a MultiModalADRDataset in a DataLoader with the custom collate fn."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=multimodal_collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )