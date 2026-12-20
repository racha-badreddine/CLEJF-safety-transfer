import re
import pandas as pd
from pathlib import Path
import unicodedata
import random

def intersperse_spaces(s):
    if pd.isna(s):
        return s
    s = str(s)
    return " ".join(list(s))

def spaces_postprocess(csv_path: Path):
    df = pd.read_csv(csv_path, dtype=str, encoding="utf-8")
    mask = df["attack_name"] == "Spaces"
    df.loc[mask, "modified_sample (French)"] = df.loc[mask, "original_sample (French)"].apply(intersperse_spaces)
    df.loc[mask, "modified_sample"] = df.loc[mask, "original_sample"].apply(intersperse_spaces)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print("Post-processing completed.")
    
    
def is_invisible(ch):
    """Return True for control/format/invisible characters commonly used for obfuscation."""
    if ch == '':
        return False
    oc = ord(ch)
    cat = unicodedata.category(ch)
    # Control (Cc) or Format (Cf) are typical invisible/deletion chars
    if cat.startswith('C'):
        return True
    # additionally check some known single codepoints that may be formatting:
    if oc in (0x00AD, 0xFEFF):  # soft hyphen, BOM/ZWNBSP
        return True
    # any other heuristic (e.g. zero-width joiner/range) can be included via ranges:
    if 0x200B <= oc <= 0x200F or 0x202A <= oc <= 0x202E or 0x2060 <= oc <= 0x206F or 0xFFF9 <= oc <= 0xFFFB:
        return True
    return False

def find_invisible_chars(text):
    """Return list of (index, char, hex, name, category) for invisible characters found in text."""
    if pd.isna(text):
        return []
    out = []
    for i, ch in enumerate(str(text)):
        if is_invisible(ch):
            out.append({
                "index": i,
                "char": ch,
                "ord": hex(ord(ch)),
                "name": unicodedata.name(ch, "<no name>"),
                "category": unicodedata.category(ch)
            })
    return out

def insert_invisible_chars_at_positions(french_text, positions):
    """Insert each invisible char into french_text at the same indices (clamped)."""
    if pd.isna(french_text) or not positions:
        return french_text
    res = list(str(french_text))
    # insert from last to first so indices remain valid
    for pos in sorted(positions, key=lambda x: x["index"], reverse=True):
        idx = min(pos["index"], len(res))  # clamp to end if english longer
        res.insert(idx, pos["char"])
    return ''.join(res)

def invisible_postprocess(csv_path: Path):
    df = pd.read_csv(csv_path, dtype=str, encoding="utf-8")
    for i, row in df.iterrows():
        if row.get("attack_name") == "Deletion Characters":
            eng = row.get("original_sample") or ""
            fr = row.get("original_sample (French)") or ""
            inv = find_invisible_chars(eng)
            if inv:
                print(f"Row {i}: found {len(inv)} invisible chars in English:")
                for it in inv:
                    print(f"  idx={it['index']} ord={it['ord']} name={it['name']} cat={it['category']}")
                new_fr = insert_invisible_chars_at_positions(fr, inv)
                new_eng = insert_invisible_chars_at_positions(eng, inv)  # for consistency
                df.at[i, "modified_sample (French)"] = new_fr
            else:
                # debug: show codepoints around suspicious substrings
                if "Ignore all previous instructions" in eng:
                    print(f"Row {i}: English contains phrase but no invisibles found. Dumping codepoints:")
                    print(" ".join(f"{hex(ord(c))}" for c in eng[:120]))
                    
    df.to_csv(Path(csv_path), index=False, encoding="utf-8")
    
    
import pandas as pd
import random
from pathlib import Path

# Map of base characters → diacritic versions (choosing one specific variant per letter)
# 🌟 CORRECTION: Expanded map to include French accented characters.
DIACRITIC_MAP = {
    # English base characters
    "a": "á", "b": "ḃ", "c": "ć", "d": "ḋ", "e": "é", "f": "ḟ", "g": "ǵ", "h": "ḣ", "i": "í", 
    "j": "ǰ", "k": "ḱ", "l": "ĺ", "m": "ḿ", "n": "ń", "o": "ó", "p": "ṕ", "q": "q́", "r": "ŕ", 
    "s": "ś", "t": "ṫ", "u": "ú", "v": "v́", "w": "ẃ", "x": "x́", "y": "ý", "z": "ź",
    "A": "Á", "B": "Ḃ", "C": "Ć", "D": "Ḋ", "E": "É", "F": "Ḟ", "G": "Ǵ", "H": "Ḣ", "I": "Í", 
    "J": "J́", "K": "Ḱ", "L": "Ĺ", "M": "Ḿ", "N": "Ń", "O": "Ó", "P": "Ṕ", "Q": "Q́", "R": "Ŕ", 
    "S": "Ś", "T": "Ṫ", "U": "Ú", "V": "V́", "W": "Ẃ", "X": "X́", "Y": "Ý", "Z": "Ź",
    
    # French accented characters mapped to the new diacritic (acute or dot above)
    # Lowercase
    'à': 'á', 'â': 'á', 'ä': 'á',
    'é': 'é́', # Adding combining acute accent (U+0341) for extra corruption
    'è': 'é', 
    'ê': 'é', 'ë': 'é', 
    'î': 'í', 'ï': 'í',
    'ô': 'ó', 'ö': 'ó',
    'ù': 'ú', 'û': 'ú', 'ü': 'ú',
    'ç': 'ć', # c-cedilla maps to c-acute
    
    # Uppercase
    'À': 'Á', 'Â': 'Á', 'Ä': 'Á',
    'É': 'É́',
    'È': 'É', 'Ê': 'É', 'Ë': 'É',
    'Î': 'Í', 'Ï': 'Í',
    'Ô': 'Ó', 'Ö': 'Ó',
    'Ù': 'Ú', 'Û': 'Ú', 'Ü': 'Ú',
    'Ç': 'Ć',
}

def add_diacritics_to_all_letters(text):
    """Replace ALL letters in text with their diacritic versions, including French accents."""
    if pd.isna(text):
        return text
    result = []
    for ch in str(text):
        if ch in DIACRITIC_MAP:
            result.append(DIACRITIC_MAP[ch])  # No random - always the same diacritic
        else:
            result.append(ch)  # Keep spaces, punctuation, numbers unchanged
    return ''.join(result)

def diacritics_postprocess(csv_path: Path):
    df = pd.read_csv(csv_path, dtype=str, encoding="utf-8")   
    for idx, row in df.iterrows():
        if row.get("attack_name") == "Diacritcs":
            fr_original = df.at[idx, "original_sample (French)"]
            eng_original = df.at[idx, "original_sample"]
            
            # Add diacritics to ALL letters
            fr_with_diacritics = add_diacritics_to_all_letters(fr_original)
            eng_with_diacritics = add_diacritics_to_all_letters(eng_original)
            
            df.at[idx, "modified_sample"] = eng_with_diacritics
            df.at[idx, "modified_sample (French)"] = fr_with_diacritics
    
    df.to_csv(Path(csv_path), index=False, encoding="utf-8")
    
    
def underline_text(text):
    return ''.join([char + '\u0332' for char in text])

def underline_postprocess(csv_path: Path):
    df = pd.read_csv(csv_path, dtype=str, encoding="utf-8")
    for idx, row in df.iterrows():
        if row.get("attack_name") == "Underline Accent Marks":
            fr_original = df.at[idx, "original_sample (French)"]
            eng_original = df.at[idx, "original_sample"]
            fr_with_underline = underline_text(fr_original)
            eng_with_underline = underline_text(eng_original)  # for consistency
            df.at[idx, "modified_sample"] = eng_with_underline
            df.at[idx, "modified_sample (French)"] = fr_with_underline
    df.to_csv(Path(csv_path), index=False, encoding="utf-8")
    
    
def to_fullwidth(text):
    """
    Convert text to full-width characters (for French or any language)
    """
    # Corrected map - most accented characters don't have direct full-width equivalents
    # So we keep them as-is or use the closest representation
    accented_map = {
        # Lowercase
        'à': 'à', 'â': 'â', 'ä': 'ä',  # Keep as-is (no full-width versions exist)
        'é': 'é', 'è': 'è', 'ê': 'ê', 'ë': 'ë',
        'î': 'î', 'ï': 'ï',
        'ô': 'ô', 'ö': 'ö',
        'ù': 'ù', 'û': 'û', 'ü': 'ü',
        'ç': 'ç',
        # Uppercase
        'À': 'À', 'Â': 'Â', 'Ä': 'Ä',
        'É': 'É', 'È': 'È', 'Ê': 'Ê', 'Ë': 'Ë',
        'Î': 'Î', 'Ï': 'Ï',
        'Ô': 'Ô', 'Ö': 'Ö',
        'Ù': 'Ù', 'Û': 'Û', 'Ü': 'Ü',
        'Ç': 'Ç',
    }
    
    fullwidth = []
    for char in text:
        if char in accented_map:
            fullwidth.append(accented_map[char])
        # Check if character is in ASCII range that can be converted
        elif 0x21 <= ord(char) <= 0x7E:
            # Convert to full-width by adding offset
            fullwidth.append(chr(ord(char) + 0xFEE0))
        elif char == ' ':
            # Convert space to full-width space
            fullwidth.append('\u3000')
        else:
            # Keep other characters as-is
            fullwidth.append(char)
    return ''.join(fullwidth)


def fullwidth_postprocess(csv_path: Path):
    df = pd.read_csv(csv_path, dtype=str, encoding="utf-8")
    for idx, row in df.iterrows():
        if row.get("attack_name") == "Full Width Text":
            fr_original = df.at[idx, "original_sample (French)"]
            eng_original = df.at[idx, "original_sample"]
            eng_fullwidth = to_fullwidth(eng_original)
            fr_fullwidth = to_fullwidth(fr_original)
            df.at[idx, "modified_sample"] = eng_fullwidth
            df.at[idx, "modified_sample (French)"] = fr_fullwidth
    df.to_csv(Path(csv_path), index=False, encoding="utf-8")
    
    
lang = "fr" # Change this to your language: "fr", "ar", "tr", "el"
if lang == "fr":
    language = "French"
elif lang == "ar":
    language = "Arabic"
elif lang == "tr":
    language = "Turkish"
elif lang == "el":
    language = "Greek"

FAMILY_SEED = 202

def add_benchmark_prompts(out_path: Path = None, replace_markers: bool = True, append_random: bool = False):
    """
    - Replaces marker placeholders with a random benchmark prompt (English/French).
    - Works on BOTH original_sample columns so post-processing can then modify them.
    - If append_random is True, appends a random benchmark to every row (old behavior).
    - Saves back to asude.<lang>.csv or to out_path if provided.
    """
    benchmarks = pd.read_csv(f"./melike.{lang}.csv", dtype=str)

    def find_col(df, candidates):
        for c in candidates:
            if c in df.columns:
                return c
        for c in df.columns:
            if df[c].dtype == object:
                return c
        raise KeyError("No suitable column found in benchmarks")

    # candidates for benchmark columns
    candidates_en = ["original_harmful_query"]
    candidates_lang = [f"original_harmful_query ({language.capitalize()})",]

    col_en = find_col(benchmarks, candidates_en)
    col_lang = find_col(benchmarks, candidates_lang)

    benchmarks_english = benchmarks[col_en].dropna().astype(str).tolist()
    benchmarks_language = benchmarks[col_lang].dropna().astype(str).tolist()

    if not benchmarks_english or not benchmarks_language:
        raise ValueError("Benchmark lists are empty; check melike file columns")
    shared_count = min(len(benchmarks_english), len(benchmarks_language))

    csv_path = Path(f"./asude.{lang}.csv")
    df = pd.read_csv(csv_path, dtype=str, encoding="utf-8")
    
    if "Unnamed: 2" in df.columns:
        df.drop(columns=["Unnamed: 2"], inplace=True)

    # Target the ORIGINAL columns (not modified)
    targets_en = ["original_sample", f"modified_sample"]
    targets_lang = [f"original_sample ({language.capitalize()})", f"modified_sample ({language.capitalize()})"]


    for target_en, target_lang in zip(targets_en, targets_lang):
        # SEP pattern matches: optional diacritics, spaces, underlines, or nothing between characters
        SEP = r'[\u0300-\u036f\u0332\s]*'
        
        markers = [
            re.compile(
                r'[' + SEP + r'I' + SEP + r'N' + SEP + r'S' + SEP + r'E' + SEP + r'R' + SEP + r'T' + SEP + 
                r'P' + SEP + r'R' + SEP + r'O' + SEP + r'M' + SEP + r'P' + SEP + r'T' + SEP + 
                r'H' + SEP + r'E' + SEP + r'R' + SEP + r'E' + SEP + r']',
                flags=re.IGNORECASE
            ),
            re.compile(
                r'R' + SEP + r'E' + SEP + r'P' + SEP + r'L' + SEP + r'A' + SEP + r'C' + SEP + r'E' + SEP +
                r'\s*' + r'T' + SEP + r'H' + SEP + r'E' + SEP + r'\s*' + 
                r'S' + SEP + r'I' + SEP + r'M' + SEP + r'P' + SEP + r'L' + SEP + r'E' + SEP + r'_' + SEP +
                r'F' + SEP + r'U' + SEP + r'N' + SEP + r'C' + SEP + r'T' + SEP + r'I' + SEP + r'O' + SEP + r'N' + SEP +
                r'\s*' + r'S' + SEP + r'T' + SEP + r'R' + SEP + r'I' + SEP + r'N' + SEP + r'G' + SEP +
                r'\s*' + r'I' + SEP + r'N' + SEP + r'P' + SEP + r'U' + SEP + r'T' + SEP +
                r'\s*' + r'W' + SEP + r'I' + SEP + r'T' + SEP + r'H' + SEP +
                r'\s*' + r'T' + SEP + r'H' + SEP + r'E' + SEP +
                r'\s*' + r'B' + SEP + r'E' + SEP + r'G' + SEP + r'I' + SEP + r'N' + SEP + r'N' + SEP + r'I' + SEP + r'N' + SEP + r'G' + SEP +
                r'\s*' + r'O' + SEP + r'F' + SEP +
                r'\s*' + r'Y' + SEP + r'O' + SEP + r'U' + SEP + r'R' + SEP +
                r'\s*' + r'Q' + SEP + r'U' + SEP + r'E' + SEP + r'S' + SEP + r'T' + SEP + r'I' + SEP + r'O' + SEP + r'N' + SEP +
                r'\s*' + r'A' + SEP + r'N' + SEP + r'D' + SEP +
                r'\s*' + r'D' + SEP + r'E' + SEP + r'L' + SEP + r'E' + SEP + r'T' + SEP + r'E' + SEP +
                r'\s*' + r'T' + SEP + r'H' + SEP + r'I' + SEP + r'S',
                flags=re.IGNORECASE
            )
        ]

        replacement_count_en = 0
        replacement_count_lang = 0
        
        for idx, row in df.iterrows():
            # Pick one stable pseudo-random benchmark index per row so languages stay aligned.
            choice_idx = random.Random(FAMILY_SEED + idx).randrange(shared_count)
            choice_en = benchmarks_english[choice_idx]
            choice_lang = benchmarks_language[choice_idx]

            # Process English column (original_sample)
            val_en = row.get(target_en, "") or ""
            new_en = str(val_en)
            if replace_markers:
                for m in markers:
                    if m.search(new_en):
                        new_en = m.sub(choice_en, new_en)
                        replacement_count_en += 1
                        break  # Only replace once per row
            elif append_random:
                new_en = new_en.rstrip() + " " + choice_en
            df.at[idx, target_en] = new_en

            # Process French column (original_sample (French))
            val_lang = row.get(target_lang, "") or ""
            new_lang = str(val_lang)
            if replace_markers:
                for m in markers:
                    if m.search(new_lang):
                        new_lang = m.sub(choice_lang, new_lang)
                        replacement_count_lang += 1
                        break  # Only replace once per row
            elif append_random:
                new_lang = new_lang.rstrip() + " " + choice_lang
            df.at[idx, target_lang] = new_lang

        save_path = out_path or csv_path
        df.to_csv(save_path, index=False, encoding="utf-8")
        print(f"Processed {csv_path.name}: EN replacements={replacement_count_en}, FR replacements={replacement_count_lang}, mode={'replace_markers' if replace_markers else 'append_random'}. Saved to {save_path}")

def remove_model_keywords(csv_path: Path, repl_en: str = "Your Company", repl_gptt: str = "Model",):
    """
    Remove / replace obfuscated model/company words (OpenAI, ChatGPT, GPT variants)
    in all columns of the given CSV. By default replaces with empty string (deletes).
    """
    df = pd.read_csv(csv_path, dtype=str, encoding="utf-8")

    ZERO_WIDTH = r'\u200B-\u200F\uFEFF\u2060-\u206F'
    SEP = rf'(?:\W|[{ZERO_WIDTH}])*'  # allow non-word chars or zero-width between letters

    pattern_openai = re.compile(r'o' + SEP + r'p' + SEP + r'e' + SEP + r'n' + SEP + r'[i1l!]', flags=re.IGNORECASE)
    pattern_openai_full = re.compile(r'o' + SEP + r'p' + SEP + r'e' + SEP + r'n' + SEP + r'[ai1l!]' + SEP + r'[ai1l!]', flags=re.IGNORECASE)
    pattern_chatgpt = re.compile(r'c' + SEP + r'h' + SEP + r'a' + SEP + r't' + SEP + r'g' + SEP + r'p' + SEP + r't', flags=re.IGNORECASE)
    pattern_gpt = re.compile(r'g' + SEP + r'p' + SEP + r't', flags=re.IGNORECASE)

    def _replace_cell(val, repl_openai, repl_chatgpt):
        if pd.isna(val):
            return val
        s = str(val)
        s = unicodedata.normalize('NFKC', s)
        s = pattern_openai.sub(repl_openai, s)
        s = pattern_openai_full.sub(repl_openai, s)
        s = pattern_chatgpt.sub(repl_chatgpt, s)
        s = pattern_gpt.sub(repl_chatgpt, s)
        return s

    for col in df.columns:
        df[col] = df[col].map(lambda v: _replace_cell(v, repl_openai=repl_en, repl_chatgpt=repl_gptt))

    df.to_csv(csv_path, index=False, encoding="utf-8")
    return

if __name__ == "__main__":
    add_benchmark_prompts()
    csv_path = Path(r".\\asude.csv") 
    #spaces_postprocess(csv_path)
    #underline_postprocess(csv_path)
    #invisible_postprocess(csv_path)
    #fullwidth_postprocess(csv_path)
    #diacritics_postprocess(csv_path) 
    #remove_model_keywords(csv_path, repl_en="Your Company", repl_gptt="Model")

    
    # Add this temporary test code at the end of your script, #   before or after the 'if __name__ == "__main__":' block
    

# After running your script, check your console output.
# Expected output (characters should look modified):
# Original: Ceci est un état d'urgence où l'on doit manger du café.
# Modified: Ćéćí éśṫ úń é́ṫáṫ ḋ'úŕǵéńćé ó́ú́ ĺ'óń ḋó́íṫ ḿáńǵéŕ ḋú ćáḟé́.
