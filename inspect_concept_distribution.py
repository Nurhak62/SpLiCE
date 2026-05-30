# import torch
# import torch.nn.functional as F
# import splice
# import os

# # Define the directories to process (WordNet IDs)
# directories = ['train', 'val'] # ['n01443537', 'n01534433', 'n02085620', 'n02088364', 'n02099601', 'n02099712', 'n02106662', 'n02108915', 'n02123045', 'n02123159', 'n02123394', 'n02123597', 'n02124075', 'n02132136'] # ['n02099601', 'n02099712', 'n02106662', 'n02108915', 'n02088364', 'n02123045', 'n02123394', 'n02123597', 'n02124075']

# # Create the output directory if it doesn't exist
# output_folder = "coco/splice_features_test" #"concept_distribution_clip/normalized_softmax"
# os.makedirs(output_folder, exist_ok=True)

# # Get the vocabulary once
# print("Loading vocabulary...")
# voc = splice.get_vocabulary('mscoco', -1)

# # Process each directory
# for dir_name in directories:
#     path = f'coco/splice_features_test/{dir_name}'
#     if not os.path.exists(path):
#         print(f"Directory {path} does not exist. Skipping.")
#         continue
    
#     files = [f for f in os.listdir(path) if f.endswith('.pth')]
#     if not files:
#         print(f"Directory {dir_name} is empty. Skipping.")
#         continue
        
#     print(f"Processing {len(files)} files for class {dir_name}...")
    
#     # Create a single PyTorch tensor to keep a running tally of all 10,000 concepts
#     concept_tallies = torch.zeros(len(voc), dtype=torch.float32) # torch.int32
    
#     # Process each .pth file
#     for file in files:
#         file_path = os.path.join(path, file)
#         w = torch.load(file_path).flatten()
        
#         # Instantly add the non-zero locations to our master tally
#         concept_tallies += w # (w != 0).int()
    
#     concept_normalized = concept_tallies / len(files) # concept_tallies.sum() # delete
#     print(len(files), "files processed. Total tally across all concepts:", concept_tallies.sum().item())
#     # Find which concepts have a tally greater than 0
#     concept_probs = F.softmax(concept_normalized, dim=0)
#     active_indices = torch.nonzero(concept_probs, as_tuple=True)[0] # change
    
#     # Prepare the output text file
#     output_file_path = os.path.join(output_folder, f"{dir_name}_distribution.txt")
    
#     with open(output_file_path, "w") as f:
#         if len(active_indices) > 0:
#             # Match the indices to words
#             results = [(voc[idx], concept_probs[idx].item()) for idx in active_indices] # change
            
#             # Sort by count, descending
#             results.sort(key=lambda x: x[1], reverse=True)
            
#             # Write the results to the file
#             for concept, count in results:
#                 f.write(f"{concept}: {count}\n")
#             print(f" -> Saved {len(results)} concepts to {output_file_path}")
#         else:
#             f.write("No concepts found.\n")
#             print(f" -> No concepts found. Saved empty state to {output_file_path}")

# print("\nDone! All distributions have been written to the 'concept_distribution' folder.")


import torch
import torch.nn.functional as F
import splice
import os

directories = ['train', 'val']
output_folder = "coco/splice_features_test"
os.makedirs(output_folder, exist_ok=True)

print("Loading vocabulary...")
voc = splice.get_vocabulary('mscoco', -1)

for dir_name in directories:
    path = f'coco/splice_features_test/{dir_name}'
    if not os.path.exists(path): continue
    
    files = [f for f in os.listdir(path) if f.endswith('.pth')]
    if not files: continue
        
    print(f"Processing {len(files)} files for class {dir_name}...")
    
    # --- DYNAMIC INITIALIZATION ---
    # Load first file to see the actual size of the concept vectors
    first_w = torch.load(os.path.join(path, files[0])).flatten()
    actual_size = first_w.size(0)
    
    occurrence_counts = torch.zeros(actual_size, dtype=torch.int32)
    activation_sums = torch.zeros(actual_size, dtype=torch.float32)
    
    for file in files:
        file_path = os.path.join(path, file)
        w = torch.load(file_path).flatten()
        
        # Ensure we don't crash if one file is a different size
        if w.size(0) != actual_size:
            continue

        occurrence_counts += (w != 0).int()
        activation_sums += w

    # --- OUTPUT 1: Integer Counts ---
    count_file_path = os.path.join(output_folder, f"{dir_name}_counts.txt")
    active_indices_counts = torch.nonzero(occurrence_counts, as_tuple=True)[0]
    
    # Use min() to prevent IndexErrors if voc is larger or smaller than data
    count_results = [(voc[idx], occurrence_counts[idx].item()) 
                     for idx in active_indices_counts if idx < len(voc)]
    count_results.sort(key=lambda x: x[1], reverse=True)
    
    with open(count_file_path, "w") as f:
        for concept, count in count_results:
            f.write(f"{concept}: {count}\n")

    # --- OUTPUT 2: Normalized Activations ---
    avg_activations = activation_sums / len(files)
    norm_file_path = os.path.join(output_folder, f"{dir_name}_normalized.txt")
    active_indices_norm = torch.nonzero(avg_activations, as_tuple=True)[0]
    
    norm_results = [(voc[idx], avg_activations[idx].item()) 
                    for idx in active_indices_norm if idx < len(voc)]
    norm_results.sort(key=lambda x: x[1], reverse=True)
    
    with open(norm_file_path, "w") as f:
        for concept, val in norm_results:
            f.write(f"{concept}: {val:.6f}\n")

print("\nDone! Check the 'coco/splice_features_test' folder.")