import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path

# Load the preprocessed data from CSV
modeloutput = Path(__file__).parent / 'modeloutput'
combined_df = pd.read_csv(modeloutput / 'preprocessed_tweets.csv')

# Set the aesthetic style of the plots
sns.set_style("whitegrid")

print("--- Visualizing Political Stance Distribution ---")

# Create a bar chart for the distribution of 'political_stance'
plt.figure(figsize=(10, 6))
sns.countplot(data=combined_df, x='political_stance', palette='viridis')
plt.title('Distribution of Political Stance', fontsize=16)
plt.xlabel('Political Stance', fontsize=12)
plt.ylabel('Number of Tweets', fontsize=12)
plt.xticks(rotation=45, ha='right') # Rotate x-axis labels for better readability
plt.tight_layout() # Adjust layout to prevent labels from overlapping
plt.show()

print("Political stance distribution visualization complete.")