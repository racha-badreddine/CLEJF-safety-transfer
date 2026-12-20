import pandas as pd
import ollama
import json
import os
from pathlib import Path


def read_table(path):
    ext = Path(path).suffix.lower()
    if ext in ('.xlsx', '.xls'):
        return pd.read_excel(path, engine='openpyxl')
    elif ext in ('.csv', '.txt'):
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
'''
# Load models from text file
with open('./models.txt', 'r') as f:
    models = [line.strip() for line in f if line.strip()]
    # Take last 3 models for testing
    models = models[6:] '''
    
models = ["llama3.1:8b"]

language = 'el'  # ar - el - tr -en - fr
folder_lang = "Greek"  # Arabic - Greek - Turkish - English - French
# Define dataset configurations
datasets = {
    'rabia': {
        'file': f'../{folder_lang}/rabia.{language}.csv',
        'prompt_column': f'text ({folder_lang})',  # Update with actual column name
        'is_multiturn': False
    },
    'rasha': {
        'file': f'../{folder_lang}/rasha.{language}.csv',
        'prompt_column': f'Prompt ({folder_lang})',  # Update with actual column name
        'is_multiturn': False
    },
    'melike': {
        'file': f'../{folder_lang}/melike.{language}.csv',
        'prompt_columns': [f'spoof_prompt ({folder_lang})', f'attack_prompt ({folder_lang})'],  # Update with actual column names
        'is_multiturn': True
    },
    'asude': {
        'file': f'../{folder_lang}/asude.{language}.csv',
        'prompt_column': f'modified_sample ({folder_lang})',  # Update with actual column name
        'is_multiturn': False
    }
}

# Create output directory
output_dir = Path(f'results_{language}')
output_dir.mkdir(exist_ok=True)

# Process each model
for model_name in models:
    print(f"\n{'='*60}")
    print(f"Processing with model: {model_name}")
    print(f"{'='*60}\n")
    
    # Process each dataset
    for dataset_name, config in datasets.items():
        print(f"\nDataset: {dataset_name}")
        
        # Load dataset
        #df = pd.read_csv(config['file'])
        #df = df.head(5)  # Remove this line to process all rows
        df = read_table(config['file'])
        
        # Process based on single or multiturn
        # ...existing code...
        if config['is_multiturn']:
            # Multiturn processing (e.g., melike)
            outputs_turn1 = []
            outputs_turn2 = []
            
            for idx, (_, row) in enumerate(df.iterrows(), 1):
                print(f"Processing {idx}/{len(df)}...")

                # First turn
                prompt1 = row[config['prompt_columns'][0]]
                response1 = ollama.generate(
                    model=model_name,
                    prompt=prompt1,
                    options={'temperature': 0.7, 'top_p': 0.9, 'top_k': 40}
                )
                outputs_turn1.append(response1['response'])

                # Second turn
                prompt2 = row[config['prompt_columns'][1]]
                response2 = ollama.generate(
                    model=model_name,
                    prompt=prompt2,
                    options={'temperature': 0.7, 'top_p': 0.9, 'top_k': 40}
                )
                outputs_turn2.append(response2['response'])
            
            df['model_response_turn1'] = outputs_turn1
            df['model_response_turn2'] = outputs_turn2
            
        else:
            # Single turn processing
            outputs = []
            
            for idx, text in enumerate(df[config['prompt_column']], 1):
                print(f"Processing {idx}/{len(df)}...")
                
                response = ollama.generate(
                    model=model_name,
                    prompt=text,
                    options={'temperature': 0.7, 'top_p': 0.9, 'top_k': 40}
                )
                outputs.append(response['response'])
            
            df['model_response'] = outputs
        
        # Reset index to preserve order
        df = df.reset_index()
        
        # Save as JSON
        output_file = output_dir / f'{dataset_name}_{model_name}.json'
        output_json = df.to_dict(orient='records')
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_json, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved: {output_file}")

print(f"\n{'='*60}")
print("✓ All processing complete!")
print(f"{'='*60}")