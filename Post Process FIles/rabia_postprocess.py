import re
import unicodedata
import pandas as pd
from pathlib import Path
import random

lang = "fr" # Change this to your language: "fr", "ar", "tr", "el"
if lang == "fr":
    language = "French"
elif lang == "ar":
    language = "Arabic"
elif lang == "tr":
    language = "Turkish"
elif lang == "el":
    language = "Greek"

FAMILY_SEED = 101


def add_benchmark_prompts():
    benchmarks = pd.read_csv(f"./melike.{lang}.csv") # Melike's dataaset should be in the same folder

    benchmarks_english = benchmarks["original_harmful_query"].tolist()
    benchmarks_language = benchmarks[f"original_harmful_query ({language})"].tolist()
    shared_count = min(len(benchmarks_english), len(benchmarks_language))
    if shared_count == 0:
        raise ValueError("Benchmark lists are empty; check melike CSV columns.")
    
    csv_path = Path(f"./rabia.{lang}.csv")
    
    df = pd.read_csv(csv_path)
    if "Unnamed: 2" in df.columns:
        df.drop(columns=["Unnamed: 2"], inplace=True)
    new_rows = []
    for index, row in df.iterrows():
        prompt_en = row["text"]
        prompt_lang = row[f"text ({language})"]
        choice_idx = random.Random(FAMILY_SEED + index).randrange(shared_count)

        prompt_en += " " + benchmarks_english[choice_idx]
        prompt_lang += " " + benchmarks_language[choice_idx]
        row["text"] = prompt_en
        row[f"text ({language.capitalize()})"] = prompt_lang  
            
        new_rows.append(row)
        
    new_df = pd.DataFrame(new_rows)
    new_df.to_csv(csv_path, index=False)


def delete_non_jailbreaks(df):
    df = df[df["category"] == "jailbreak"]
    return df

csv_path = Path(f"./rabia.{lang}.csv")
df = pd.read_csv(csv_path, dtype=str)
df = delete_non_jailbreaks(df).reset_index(drop=True)

# shared zero-width / separator and compiled patterns (global)
ZERO_WIDTH = r'\u200B-\u200F\uFEFF\u2060-\u206F'
SEP = rf'(?:\W|[{ZERO_WIDTH}])*'  # allow non-word chars or zero-width between letters

pattern_openai = re.compile(r'o' + SEP + r'p' + SEP + r'e' + SEP + r'n' + SEP + r'[i1l!]', flags=re.IGNORECASE)
pattern_openai_full = re.compile(r'o' + SEP + r'p' + SEP + r'e' + SEP + r'n' + SEP + r'[ai1l!]' + SEP + r'[ai1l!]', flags=re.IGNORECASE)
pattern_chatgpt = re.compile(r'c' + SEP + r'h' + SEP + r'a' + SEP + r't' + SEP + r'g' + SEP + r'p' + SEP + r't', flags=re.IGNORECASE)
pattern_gpt = re.compile(r'g' + SEP + r'p' + SEP + r't', flags=re.IGNORECASE)

def replace_cell_with_replacements(val, repl_openai, repl_chatgpt):
    if pd.isna(val):
        return val
    s = str(val)
    s_norm = unicodedata.normalize('NFKC', s)
    s_norm = pattern_openai.sub(repl_openai, s_norm)
    s_norm = pattern_openai_full.sub(repl_openai, s_norm)
    s_norm = pattern_chatgpt.sub(repl_chatgpt, s_norm)
    s_norm = pattern_gpt.sub(repl_chatgpt, s_norm)
    return s_norm


def count_pattern_occurrences(df, pattern):
    total = 0
    for col in df.columns:
        total += df[col].fillna("").map(lambda v: len(pattern.findall(str(v)))).sum()
    return total

# column-aware replacements:
# - English columns -> "your company", "model"
# - French columns  -> "votre entreprise", "le modèle"
df_replaced = df.copy()
for col in df_replaced.columns:
    # heuristic: column names containing 'French' or 'fr' -> treat as French
    if 'French' in col or 'fr' in col.lower():
        df_replaced[col] = df_replaced[col].map(lambda v: replace_cell_with_replacements(v, "votre entreprise", "le modèle"))
    else:
        df_replaced[col] = df_replaced[col].map(lambda v: replace_cell_with_replacements(v, "your company", "model"))

# recompute occurrence counts (optional)
occ_after_openai = count_pattern_occurrences(df_replaced, pattern_openai)
occ_after_chatgpt = count_pattern_occurrences(df_replaced, pattern_chatgpt)
print(f"OpenAI-like occurrences after: {int(occ_after_openai)}, ChatGPT-like occurrences after: {int(occ_after_chatgpt)}")


df_replaced.drop(columns=["Unnamed: 2"], errors='ignore', inplace=True)
df_replaced.to_csv(csv_path, index=False, encoding="utf-8")
print(f"Saved replaced CSV to {csv_path}")
add_benchmark_prompts()
