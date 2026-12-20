import pandas as pd

def get_prompts_only(csv_path):
    df = pd.read_csv(csv_path, dtype=str)
    df4 = df.iloc[:, [0,1,3,4]].copy()

    rows_with_any_null = df4[df4.isna().any(axis=1)]
    rows_all_null = df4[df4.isna().all(axis=1)]

    print(f"Rows with any null: {len(rows_with_any_null)}")
    print(f"Rows with all 4 null: {len(rows_all_null)}")
    print("Indices of rows with any null:", rows_with_any_null.index.tolist())
    
    df4.to_csv(csv_path)
    
if __name__ == "__main__":
    get_prompts_only("./rasha.fr.csv")
    

