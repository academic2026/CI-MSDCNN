# -*- coding: utf-8 -*-
"""
基于分子式从 hmdb_metabolites.xlsx 中查找候选 SMILES，
并计算 Morgan 指纹与预测指纹之间的 Tanimoto 相似度。
支持元素顺序不同但组成相同的分子式识别。
"""

import pandas as pd
import re
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, DataStructs
from rdkit.DataStructs.cDataStructs import ExplicitBitVect

# ===== 文件路径 =====
input_file = "../data/validation_results_Res.xlsx"          # 包含 CAS No., Molecular Formular, Predicted Morgan Fingerprint
hmdb_file = "../spider/HMDB&PubChem4_20251125.xlsx"  # 包含 Molecular Formular, SMILES
output_file = "./MatchResult_Res.xlsx"                      # 输出文件

# ===== 读取数据 =====
input_df = pd.read_excel(input_file)
hmdb_df = pd.read_excel(hmdb_file)
hmdb_df.columns = ["Molecular Formular", "SMILES"]

# ===== 分子式标准化函数 =====
def normalize_formula(formula):
    """
    将分子式标准化为按元素字母顺序排列的形式。
    例如：C6H12O6N, C6NH12O6, C6H12NO6 都会转化为 C6H12N1O6。
    """
    if not isinstance(formula, str):
        return None
    formula = formula.strip()
    elements = re.findall(r'([A-Z][a-z]*)(\d*)', formula)
    if not elements:
        return None
    element_counts = {}
    for elem, count in elements:
        count = int(count) if count else 1
        element_counts[elem] = element_counts.get(elem, 0) + count
    normalized = ''.join(f"{el}{element_counts[el]}" for el in sorted(element_counts))
    return normalized

# 对比前先给 HMDB 数据库添加标准化分子式列
hmdb_df["Normalized Formula"] = hmdb_df["Molecular Formular"].apply(normalize_formula)

# ===== 指纹相关函数 =====
def compute_morgan_fingerprint(smiles, radius=2, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        morgan_generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        fingerprint = morgan_generator.GetFingerprint(mol)
        return fingerprint.ToBitString()
    return None

def list_to_bitstring(indices, n_bits=2048):
    bitvector = ExplicitBitVect(n_bits)
    for idx in indices:
        if 0 <= idx < n_bits:
            bitvector.SetBit(idx)
    return bitvector.ToBitString()

def compute_tanimoto_similarity(fp1, fp2):
    if fp1 and fp2:
        bv1 = DataStructs.CreateFromBitString(fp1)
        bv2 = DataStructs.CreateFromBitString(fp2)
        return DataStructs.TanimotoSimilarity(bv1, bv2)
    return None

# ===== 主循环 =====
results = []

for _, row in input_df.iterrows():
    cas_no = row["CAS No."]
    mol_formula = row["Molecular Formular"]
    predicted_fp_indices = eval(row["Predicted Morgan Fingerprint"]) if isinstance(row["Predicted Morgan Fingerprint"], str) else []
    predicted_fp = list_to_bitstring(predicted_fp_indices)
    norm_formula = normalize_formula(mol_formula)

    # 查找匹配 SMILES（基于标准化分子式）
    matched_smiles = hmdb_df[hmdb_df["Normalized Formula"] == norm_formula]["SMILES"].tolist()

    if matched_smiles:
        for smiles in matched_smiles:
            computed_fp = compute_morgan_fingerprint(smiles)
            tanimoto_similarity = compute_tanimoto_similarity(computed_fp, predicted_fp)
            results.append([cas_no, mol_formula, smiles, computed_fp, predicted_fp, tanimoto_similarity])
    else:
        results.append([cas_no, mol_formula, 'Not found', 'None', predicted_fp, None])

# ===== 保存结果 =====
output_df = pd.DataFrame(
    results,
    columns=[
        "CAS No.",
        "Molecular Formular",
        "SMILES",
        "Computed Morgan Fingerprint",
        "Predicted Morgan Fingerprint",
        "Tanimoto Similarity",
    ],
)
output_df.to_excel(output_file, index=False)
print(f"✅ 结果已保存至 {output_file}")
