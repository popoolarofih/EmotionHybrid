import pandas as pd
import os
from pathlib import Path
import re
import matplotlib.pyplot as plt
from collections import Counter

# Define the dataset folder path
# Replace dataset_folder definition with robust discovery
dataset_candidates = [
    Path(__file__).parent / 'dataset',
    Path(__file__).parent.parent / 'dataset',
    Path(__file__).parent / '..' / 'dataset'
]
dataset_folder = None
for p in dataset_candidates:
    p = p.resolve()
    if p.exists() and p.is_dir():
        dataset_folder = p
        break
if dataset_folder is None:
    raise FileNotFoundError("Could not locate 'dataset' folder. Checked: " + ", ".join(str(x.resolve()) for x in dataset_candidates))

print(f"Using dataset folder: {dataset_folder}")

# Auto-discover files (xlsx or csv) that look like the preprocessed tweet exports
file_glob = list(dataset_folder.glob('Proprocessed*.*')) + list(dataset_folder.glob('*Tweet*.*'))
# map filenames to stances heuristically
file_paths_with_stance = []
for fp in file_glob:
    name = fp.name.lower()
    if 'party p' in name or 'party_p' in name or 'party p' in fp.stem:
        stance = 'Party P'
    elif 'party l' in name or 'party_l' in name:
        stance = 'Party L'
    elif 'party a' in name or 'party_a' in name:
        stance = 'Party A'
    elif 'general' in name or 'general' in fp.stem or 'content_only_general' in name:
        stance = 'General'
    else:
        # fallback: try to infer from parts or skip
        stance = 'Unknown'
    file_paths_with_stance.append((fp, stance))

# Initialize an empty list to store processed DataFrames
processed_df_list = []

# Loop through each file path, with extended support for .csv and .xlsx
for file_path, stance in file_paths_with_stance:
    if not file_path.exists():
        print(f"Warning: File not found - {file_path}")
        continue
    print(f"Loading {stance} from {file_path.name}...")
    if file_path.suffix.lower() in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path, header=None)
    elif file_path.suffix.lower() == '.csv':
        df = pd.read_csv(file_path, header=None, encoding='utf-8', engine='python')
    else:
        print(f"Skipping unsupported file type: {file_path}")
        continue
    # Normalize to have 'tweet_content' column
    if 0 in df.columns:
        df.rename(columns={0: 'tweet_content'}, inplace=True)
    elif 'tweet_content' not in df.columns and df.shape[1] >= 1:
        df.columns = ['tweet_content'] + [f'col_{i}' for i in range(1, df.shape[1])]
    df['political_stance'] = stance
    processed_df_list.append(df[['tweet_content', 'political_stance']])

if not processed_df_list:
    raise RuntimeError("No dataset files loaded. Check dataset folder contents.")

# Concatenate all processed DataFrames into a single DataFrame
combined_df = pd.concat(processed_df_list, ignore_index=True)

print("--- Step 1: Data Consolidation ---")
# Display the first 5 rows of the consolidated DataFrame
print("First 5 rows of the consolidated DataFrame:")
print(combined_df.head())

# Handle missing values in 'tweet_content'
initial_rows = combined_df.shape[0]
combined_df.dropna(subset=['tweet_content'], inplace=True)
print(f"\nRemoved {initial_rows - combined_df.shape[0]} rows with missing tweet_content.")

# Ensure 'tweet_content' is string type before cleaning
combined_df['tweet_content'] = combined_df['tweet_content'].astype(str)

# Function for text cleaning
def clean_text(text):
    text = text.lower() # Convert to lowercase
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE) # Remove URLs
    text = re.sub(r'@[\w]*', '', text) # Remove user mentions (@username)
    text = re.sub(r'#\w+', '', text) # Remove hashtags (#hashtag)
    text = re.sub(r'[^a-zA-Z\s]', '', text) # Remove special characters, numbers, punctuation
    text = re.sub(r'\s+', ' ', text).strip() # Remove extra whitespace and strip leading/trailing spaces
    return text

print("\n--- Step 2: Text Cleaning ---")
# Apply the cleaning function to the 'tweet_content' column
combined_df['tweet_content'] = combined_df['tweet_content'].apply(clean_text)

# Remove rows where 'tweet_content' might have become empty after cleaning
cleaned_initial_rows = combined_df.shape[0]
combined_df = combined_df[combined_df['tweet_content'].str.strip() != '']
print(f"Removed {cleaned_initial_rows - combined_df.shape[0]} rows where tweet_content became empty after cleaning.")

# Save cleaned dataframe to modeloutput
modeloutput = Path(__file__).parent / 'modeloutput'
modeloutput.mkdir(parents=True, exist_ok=True)
preprocessed_csv = modeloutput / 'preprocessed_tweets.csv'
combined_df.to_csv(preprocessed_csv, index=False, encoding='utf-8')
print(f"Saved cleaned data to {preprocessed_csv}")

# Basic EDA: class distribution bar chart and word clouds per class

# class distribution
counts = combined_df['political_stance'].value_counts()
plt.figure(figsize=(8,5))
counts.plot(kind='bar', color='tab:blue')
plt.title('Class Distribution')
plt.ylabel('Count')
plt.tight_layout()
class_dist_png = modeloutput / 'class_distribution.png'
plt.savefig(class_dist_png)
plt.close()
print(f"Saved class distribution plot to {class_dist_png}")

# Word clouds per class (best-effort; optional dependency)
try:
    from wordcloud import WordCloud, STOPWORDS
    for stance, group in combined_df.groupby('political_stance'):
        text = " ".join(group['tweet_content'].dropna().astype(str).values)
        if not text.strip():
            continue
        wc = WordCloud(width=800, height=400, background_color='white',
                       stopwords=STOPWORDS).generate(text)
        plt.figure(figsize=(10,5))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        wc_path = modeloutput / f'wordcloud_{stance.replace(" ", "_")}.png'
        plt.savefig(wc_path, bbox_inches='tight')
        plt.close()
        print(f"Saved wordcloud for {stance} to {wc_path}")
except Exception as e:
    print("WordCloud generation skipped (missing dependency or error):", e)

print("\n--- Step 3: Inspection of Cleaned Data ---")
# Display the first 5 rows of the cleaned DataFrame
print("First 5 rows of the cleaned DataFrame:")
print(combined_df.head())

# Print the concise summary of the cleaned DataFrame
print("\nInformation about the cleaned DataFrame:")
combined_df.info()

# Display the number of rows and columns in combined_df
print("\nShape of the cleaned DataFrame (rows, columns):")
print(combined_df.shape)

# Show the value counts for the 'political_stance' column
print("\nValue counts for 'political_stance' column:")
print(combined_df['political_stance'].value_counts())