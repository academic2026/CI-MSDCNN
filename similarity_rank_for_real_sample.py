import pandas as pd

# ===== 输入输出路径 =====
input_file = r"E:\desktop\MatchResult_Res.xlsx"
output_file = r"E:\desktop\MatchResult_Res_with_max.xlsx"

# ===== 读取 Excel =====
df = pd.read_excel(input_file)

# ===== 列名设置 =====
cas_col = "CAS No."
sim_col = "Tanimoto Similarity"
mark_col = "MaxFlag"

# ===== 对每个 CAS No. 分组，找最大相似度，并标识 =====
def mark_max(group):
    max_val = group[sim_col].max()
    group[mark_col] = group[sim_col].apply(lambda x: "max" if x == max_val else "")
    return group

df = df.groupby(cas_col, group_keys=False).apply(mark_max)

# ===== 保存结果 =====
df.to_excel(output_file, index=False)

print("✅ 已完成标记，结果保存在：", output_file)
