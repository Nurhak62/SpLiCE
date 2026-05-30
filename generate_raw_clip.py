import os
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import open_clip
import splice 

# Configuration
selected_wnids = ['n01443537', 'n01534433', 'n02085620', 'n02088364', 'n02099601', 'n02099712', 'n02106662', 'n02108915', 'n02123045', 'n02123159', 'n02123394', 'n02123597', 'n02124075', 'n02132136']
data_root = '/datasets/imagenet/train'
output_dir = '/workspaces/SpLiCE/imagenet_clip/raw_clip_concepts'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 256
num_workers = 8

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

# Load standard OpenCLIP Model
print("Loading standard OpenCLIP model...")
# To match SpLiCE exactly:
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
model = model.to(device)
tokenizer = open_clip.get_tokenizer('ViT-B-32')

# Load the 10,000 vocabulary words using SpLiCE
print("Fetching vocabulary from SpLiCE and pre-computing text embeddings...")
concepts = splice.get_vocabulary('laion', 10000)

# Pre-compute the text features once
with torch.no_grad():
    text_tokens = tokenizer(concepts).to(device)
    text_features = model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True) # Normalize

# Load full dataset
print("Loading ImageNet dataset...")
dataset = ImageFolder(root=data_root, transform=preprocess)

# Filter down to ONLY the selected classes
print("Filtering dataset to selected classes...")
selected_class_indices = [dataset.class_to_idx[wnid] for wnid in selected_wnids if wnid in dataset.class_to_idx]
filtered_samples = [s for s in dataset.samples if s[1] in selected_class_indices]
dataset.samples = filtered_samples
dataset.targets = [s[1] for s in filtered_samples]

print(f"Total images to process after filtering: {len(dataset)}")

dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# Process batches
print("Starting extraction on single GPU...")
with torch.no_grad():
    for batch_idx, (images, _) in enumerate(dataloader):
        images = images.to(device)
        
        # 1. Get raw image features
        image_features = model.encode_image(images)
        
        # 2. Normalize the image features
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # 3. Calculate Concept Activations (Dot Product with Text Features)
        # Resulting shape: [Batch_size, 10000]
        concept_activations = image_features @ text_features.T
        
        # Save each embedding
        start_idx = batch_idx * batch_size
        for i, emb in enumerate(concept_activations):
            sample_idx = start_idx + i
            if sample_idx >= len(dataset):
                break
            img_path = dataset.samples[sample_idx][0]
            wnid = os.path.basename(os.path.dirname(img_path))
            img_id = os.path.basename(img_path).split('.')[0]
            emb_path = os.path.join(output_dir, wnid, f"{img_id}.pth")
            os.makedirs(os.path.dirname(emb_path), exist_ok=True)
            
            # Save the calculated concept activation vector
            torch.save(emb.cpu(), emb_path)

        if batch_idx % 10 == 0:
            print(f"Processed batch {batch_idx}")

print(f"Finished processing {len(dataset)} images")
print(f"Embeddings saved to {output_dir}")
print("Done!")