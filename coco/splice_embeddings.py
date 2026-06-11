import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import json
import torch
from PIL import Image
from tqdm import tqdm
import splice

# Configuration
device = 'cuda' if torch.cuda.is_available() else 'cpu'
output_base_dir = '/workspaces/SpLiCE/coco/splice_features_bigrams_l1_015'

# Paths (same JSON files as clip_coco.py)
train_json = '/workspaces/SpLiCE/coco/cocologic_train_final.json'
val_json = '/workspaces/SpLiCE/coco/cocologic_test_final.json'
image_dir = '/datasets/coco/images'

# Load Splice model with coco_logic vocabulary
print("Loading Splice model...")
model = splice.load(
    name="open_clip:ViT-B-32",
    vocabulary="laion_bigrams", # mscoco
    device=device,
    l1_penalty=0.15,
    return_weights=True
)
preprocess = splice.get_preprocess("open_clip:ViT-B-32")


def precompute_splice_features(json_path, image_dir, output_dir):
    """Process images listed in a JSON file and save SpLiCE embeddings."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    os.makedirs(output_dir, exist_ok=True)

    for image_id, sample in tqdm(data['images'].items(), desc=f"Processing {os.path.basename(json_path)}"):
        file_name = sample['file_name']
        image_path = os.path.join(image_dir, file_name)

        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            continue

        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_input = preprocess(image).unsqueeze(0).to(device)

        # Get SpLiCE sparse weights
        with torch.no_grad():
            embedding = model.encode_image(image_input)

        # Save as .pth file keyed by image_id
        output_file = os.path.join(output_dir, f"{image_id}.pth")
        torch.save(embedding.squeeze(0).cpu(), output_file)


# Precompute for train
train_output_dir = os.path.join(output_base_dir, 'train')
precompute_splice_features(train_json, image_dir, train_output_dir)

# Precompute for val
val_output_dir = os.path.join(output_base_dir, 'val')
precompute_splice_features(val_json, image_dir, val_output_dir)

print("Done! SpLiCE embeddings saved to:", output_base_dir)