import os
import json
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import splice

# Configuration
selected_wnids = ['n02099601', 'n02099712', 'n02106662', 'n02108915', 'n02088364', 'n02123045', 'n02123394', 'n02123597', 'n02124075'] # ['n02085620', 'n02123159', 'n01443537', 'n01534433', 'n02132136']  # Chihuahua, tiger cat, goldfish, robin, brown bear
data_root = '/datasets/imagenet/train'
output_dir = '/workspaces/SpLiCE/imagenet/splice'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 256
num_workers = 8
# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

class SpliceWrapper(torch.nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        
    def forward(self, images):
        # DataParallel automatically moves 'images' to a specific GPU (e.g., cuda:1)
        current_gpu = images.device
        
        # Force the underlying model's unregistered tensors to match this specific GPU
        if hasattr(self.base_model, 'image_mean'):
            self.base_model.image_mean = self.base_model.image_mean.to(current_gpu)
            
        # If the model also has an image_std, move that too just to be safe!
        if hasattr(self.base_model, 'image_std'):
            self.base_model.image_std = self.base_model.image_std.to(current_gpu)

        # Now route the forward pass
        return self.base_model.encode_image(images)

# Load Splice model
print("Loading Splice model...")
model = splice.load(
    name="open_clip:ViT-B-32",
    vocabulary="laion",
    vocabulary_size=10000,
    device='cpu',
    l1_penalty=0.25,
    return_weights=True
)

wrapped_model = SpliceWrapper(model)

# Wrap the model in DataParallel and move to GPUs
if torch.cuda.device_count() > 1:
    print(f"Let's use {torch.cuda.device_count()} GPUs!")
    wrapped_model = torch.nn.DataParallel(wrapped_model)

model = wrapped_model.to(device)

preprocess = splice.get_preprocess("open_clip:ViT-B-32")

# Load full dataset
print("Loading ImageNet dataset...")
dataset = ImageFolder(root=data_root, transform=preprocess)

# Filter to selected classes
# selected_class_indices = [dataset.class_to_idx[wnid] for wnid in selected_wnids if wnid in dataset.class_to_idx]
# filtered_samples = [s for s in dataset.samples if s[1] in selected_class_indices]
# dataset.samples = filtered_samples
# dataset.targets = [s[1] for s in filtered_samples]

print(f"Total images to process: {len(dataset)}")

dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# Process batches
with torch.no_grad():
    for batch_idx, (images, _) in enumerate(dataloader):
        images = images.to(device)
        embeddings = model(images) # model.encode_image(images)  # Sparse weights

        # Save each embedding
        start_idx = batch_idx * batch_size
        for i, emb in enumerate(embeddings):
            sample_idx = start_idx + i
            if sample_idx >= len(dataset):
                break
            img_path = dataset.samples[sample_idx][0]
            wnid = os.path.basename(os.path.dirname(img_path))
            img_id = os.path.basename(img_path).split('.')[0]
            emb_path = os.path.join(output_dir, wnid, f"{img_id}.pth")
            os.makedirs(os.path.dirname(emb_path), exist_ok=True)
            torch.save(emb.cpu(), emb_path)

        if batch_idx % 10 == 0:
            print(f"Processed batch {batch_idx}")

print(f"Finished processing {len(dataset)} images")


print(f"Embeddings saved to {output_dir}")
print("Done!")