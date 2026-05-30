import os
import torch
import splice
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# --- Configuration ---
target_class = 'n02132136'  # Let's do the Goldfish class as an example
path = f'imagenet_clip/raw_clip_concepts/{target_class}'
top_n = 30  # How many concepts to visualize (30-50 is usually best for heatmaps)
output_file = f"{target_class}_correlation_heatmap.png"

print("Loading vocabulary...")
voc = splice.get_vocabulary('laion', 10000)

files = [f for f in os.listdir(path) if f.endswith('.pth')]
print(f"Loading {len(files)} files into memory...")

# 1. Load all image vectors into one big matrix: Shape [num_images, 10000]
all_activations = []
for file in files:
    file_path = os.path.join(path, file)
    w = torch.load(file_path, map_location='cpu').flatten()
    all_activations.append(w)

# Stack them into a 2D tensor
activation_matrix = torch.stack(all_activations)

# 2. Find the Top N concepts for this class
# We sum down the columns (dim=0) to find the total activation per concept
total_sums = activation_matrix.sum(dim=0)
top_values, top_indices = torch.topk(total_sums, top_n)

# 3. Filter our big matrix to ONLY include the Top N concepts
# Shape becomes [num_images, top_n]
filtered_matrix = activation_matrix[:, top_indices]

# Get the actual words for these top indices
top_words = [voc[idx.item()] for idx in top_indices]

# 4. Convert to a Pandas DataFrame for easy correlation math
# We move the tensor to numpy to play nicely with pandas
df = pd.DataFrame(filtered_matrix.numpy(), columns=top_words)

# Calculate the Pearson correlation matrix
print("Calculating correlations...")
correlation_matrix = df.corr()

# 5. Visualize with Seaborn
print("Drawing heatmap...")
plt.figure(figsize=(12, 10)) # Make it nice and big

# Create the heatmap
sns.heatmap(
    correlation_matrix, 
    annot=False,        # Set to True if you want the exact numbers in the boxes (gets messy)
    cmap='coolwarm',    # Red for positive correlation, blue for negative
    vmin=-1, vmax=1,    # Lock the scale from -1 to 1
    center=0,
    square=True, 
    linewidths=.5
)

plt.title(f"Concept Correlation Heatmap (Top {top_n}) - Class: {target_class}")
plt.tight_layout()

# Save it!
plt.savefig(output_file, dpi=300)
print(f"Done! Heatmap saved as {output_file}")