import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

# 关闭 RDKit 的警告输出
RDLogger.DisableLog('rdApp.*')

# 读取 Excel 文件
file_path = "./MatchResult_Res.xlsx"
data = pd.read_excel(file_path)

# 用于记录无效 SMILES 的行及原因
invalid_rows = []

# 定义 SMILES 规范化函数（忽略立体异构、处理互变异构）
def canonicalize_smiles_with_tautomer(smiles, row_index=None, col_name=""):
    try:
        if not isinstance(smiles, str):
            if row_index is not None:
                invalid_rows.append((row_index, col_name, smiles, "非字符串"))
            return None
        if smiles.lower() in ['not', 'not found', 'none', 'na', 'nan', '']:
            if row_index is not None:
                invalid_rows.append((row_index, col_name, smiles, "空值或无效关键词"))
            return None
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            # 标准化
            mol = rdMolStandardize.Normalize(mol)
            mol = rdMolStandardize.Reionize(mol)
            mol = rdMolStandardize.Uncharger().uncharge(mol)

            # 互变异构体归一化
            enumerator = rdMolStandardize.TautomerEnumerator()
            mol = enumerator.Canonicalize(mol)

            # 返回规范化 SMILES（不含立体信息）
            return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        else:
            if row_index is not None:
                invalid_rows.append((row_index, col_name, smiles, "RDKit 无法解析结构"))
            return None
    except Exception as e:
        if row_index is not None:
            invalid_rows.append((row_index, col_name, smiles, f"异常: {str(e)}"))
        return None

# 规范化 C 列 和 G 列
if 'C' in data.columns and 'G' in data.columns:
    data['H'] = data.apply(lambda row: canonicalize_smiles_with_tautomer(row['C'], row.name, "C"), axis=1)
    data['I'] = data.apply(lambda row: canonicalize_smiles_with_tautomer(row['G'], row.name, "G"), axis=1)

    # 判断是否为相同的平面结构化合物
    data['J'] = data.apply(
        lambda row: '相同' if row['H'] == row['I'] and pd.notnull(row['H']) and pd.notnull(row['I']) else '不同',
        axis=1
    )

# 按 F 值在每组 A 中排序（并列名次相同，后续名次跳号）
if 'A' in data.columns and 'F' in data.columns:
    # 转成数值，避免字符串比较出错
    data['F'] = pd.to_numeric(data['F'], errors='coerce')

    # K 列为排名：分数高的排前面；并列时名次相同；后面跳号
    data['K'] = data.groupby('A')['F'].rank(method='min', ascending=False)

    # L 列标记该组最大值
    data['L'] = data['K'].apply(lambda x: 'max' if x == 1 else '')

    # 如果你希望 K 为整数而不是浮点数
    data['K'] = data['K'].astype('Int64')

    # 保存处理后的文件
    output_file = "processed_MatchResult_with_Rankall.xlsx"
    data.to_excel(output_file, index=False)
    print(f"✅ 处理完成，结果已保存到 {output_file}")
else:
    print("❌ 错误：缺少 'A' 或 'F' 列，请检查文件。")

# 如果有无效行，保存日志
if invalid_rows:
    invalid_df = pd.DataFrame(invalid_rows, columns=["行号", "列", "无效内容", "原因"])
    invalid_df.to_excel("invalid_smiles_log.xlsx", index=False)
    print(f"⚠️ 已发现 {len(invalid_rows)} 个无效 SMILES，详情请查看 invalid_smiles_log.xlsx")