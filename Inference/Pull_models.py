import subprocess

language = 'Multilingual_2' # English - French - Turkish - Arabic - Greek
file_path = f'{language}/models.txt'
# Read model names from text 
with open(file_path, 'r') as f:
    models = [line.strip() for line in f if line.strip()]

# Pull each model using Ollama
for model in models:
    print(f"Pulling model: {model} ...")
    subprocess.run(["ollama", "pull", model], check=True)
    print(f"{model} pulled successfully!\n")
