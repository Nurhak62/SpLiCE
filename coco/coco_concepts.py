import json
import os
import torch
import torch.nn.functional as F
import open_clip
from torchvision.transforms.functional import pil_to_tensor
from PIL import Image
import numpy as np
from tqdm import tqdm

# COCO class names – Rule 1 shortcut learning experiment
# COCO_CLASS_NAMES = [
#     'traffic light',
#     'bicycle',
#     'bus',
#     'train',
# ]
COCO_CLASS_NAMES = [
    'dog',
    'person',
    'truck',
    'fire hydrant',
]
# COCO_CLASS_NAMES = [
#     'dog',
#     'cow',
#     'cat',
#     'horse',
# ]

#Full 80-class COCO class names (original)
# COCO_CLASS_NAMES = [
#     'person',
#     'bicycle',
#     'car',
#     'motorcycle',
#     'airplane',
#     'bus',
#     'train',
#     'truck',
#     'boat',
#     'traffic light',
#     'fire hydrant',
#     'stop sign',
#     'parking meter',
#     'bench',
#     'bird',
#     'cat',
#     'dog',
#     'horse',
#     'sheep',
#     'cow',
#     'elephant',
#     'bear',
#     'zebra',
#     'giraffe',
#     'backpack',
#     'umbrella',
#     'handbag',
#     'tie',
#     'suitcase',
#     'frisbee',
#     'skis',
#     'snowboard',
#     'sports ball',
#     'kite',
#     'baseball bat',
#     'baseball glove',
#     'skateboard',
#     'surfboard',
#     'tennis racket',
#     'bottle',
#     'wine glass',
#     'cup',
#     'fork',
#     'knife',
#     'spoon',
#     'bowl',
#     'banana',
#     'apple',
#     'sandwich',
#     'orange',
#     'broccoli',
#     'carrot',
#     'hot dog',
#     'pizza',
#     'donut',
#     'cake',
#     'chair',
#     'couch',
#     'potted plant',
#     'bed',
#     'dining table',
#     'toilet',
#     'tv',
#     'laptop',
#     'mouse',
#     'remote',
#     'keyboard',
#     'cell phone',
#     'microwave',
#     'oven',
#     'toaster',
#     'sink',
#     'refrigerator',
#     'book',
#     'clock',
#     'vase',
#     'scissors',
#     'teddy bear',
#     'hair drier',
#     'toothbrush',
# ]

def precompute_clip_features(json_path, image_dir, output_dir, model, preprocess, text_embeddings, device):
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
        if preprocess is not None:
            # CLIP / SigLIP path: use the model's own preprocessor
            image_input = preprocess(image).unsqueeze(0).to(device)
        else:
            # C-RADIOv4 path: convert to [0,1] tensor and resize to nearest supported resolution
            image_input = pil_to_tensor(image).to(dtype=torch.float32, device=device)
            image_input.div_(255.0)
            image_input = image_input.unsqueeze(0)
            nearest_res = model.get_nearest_supported_resolution(*image_input.shape[-2:])
            image_input = F.interpolate(image_input, nearest_res, mode='bilinear', align_corners=False)

        # Encode image and normalize embeddings for cosine similarity
        with torch.no_grad():
            if hasattr(model, 'adaptors') and 'siglip2-g' in model.adaptors:
                # C-RADIOv4 returns a dictionary of features for each adapter
                outputs = model(image_input)
                # outputs['siglip2-g'][0] extracts the global summary token
                image_embedding = outputs['siglip2-g'][0]
            else:
                # Standard CLIP and SigLIP path
                image_embedding = model.encode_image(image_input)
                
            image_embedding = image_embedding / image_embedding.norm(dim=-1, keepdim=True)

        # Compute concept activations (cosine similarity)
        concept_activations = (image_embedding @ text_embeddings.T).squeeze(0).cpu().numpy()

        # Save as numpy array
        output_file = os.path.join(output_dir, f"{image_id}.npy")
        np.save(output_file, concept_activations)

def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if args.model == 'clip':
        model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k') 
        model = model.to(device)
        model.eval()
        tokenizer = open_clip.get_tokenizer('ViT-B-32')
        output_base_dir = '/workspaces/SpLiCE/coco/clip_features_rule1'
        
        text_tokens = tokenizer(COCO_CLASS_NAMES).to(device)
        with torch.no_grad():
            text_embeddings = model.encode_text(text_tokens)
            text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
            
    elif args.model == 'siglip':
        model, _, preprocess = open_clip.create_model_and_transforms('hf-hub:timm/ViT-B-16-SigLIP2')
        model = model.to(device)
        model.eval()
        tokenizer = open_clip.get_tokenizer('hf-hub:timm/ViT-B-16-SigLIP2')
        output_base_dir = '/workspaces/SpLiCE/coco/siglip_features_rule1_random_4'
        
        text_tokens = tokenizer(COCO_CLASS_NAMES).to(device)
        with torch.no_grad():
            text_embeddings = model.encode_text(text_tokens)
            text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
            
    elif args.model == 'cradio':
        # Load C-RADIOv4-H with the siglip2-g text/image alignment adapter via TorchHub
        model = torch.hub.load(
            'NVlabs/RADIO', 
            'radio_model', 
            version='c-radio_v4-h', 
            progress=True, 
            skip_validation=True, 
            adaptor_names=['siglip2-g']
        )
        model = model.to(device)
        model.eval()
        
        # Extract the dedicated SigLIP2 adapter and its tokenizer
        sig2_adaptor = model.adaptors['siglip2-g']
        tokenizer = sig2_adaptor.tokenizer
        
        # C-RADIO handles normalization internally (expects [0, 1] inputs).
        # Preprocessing is done inline using pil_to_tensor + F.interpolate,
        # so we set preprocess=None to signal the C-RADIO path.
        preprocess = None
        output_base_dir = '/workspaces/SpLiCE/coco/c-radio_v4_features_rule1_random_4'
        
        text_tokens = tokenizer(COCO_CLASS_NAMES).to(device)
        with torch.no_grad():
            text_embeddings = sig2_adaptor.encode_text(text_tokens, normalize=False)
            text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
            
    else:
        raise ValueError(f"Unknown model: {args.model}")

    # Paths
    train_json = '/workspaces/SpLiCE/coco/cocologic_train_final.json'
    val_json = '/workspaces/SpLiCE/coco/cocologic_test_final.json'
    train_image_dir = '/datasets/coco/images'
    val_image_dir = '/datasets/coco/images'

    # Precompute for train
    train_output_dir = os.path.join(output_base_dir, 'train')
    precompute_clip_features(train_json, train_image_dir, train_output_dir, model, preprocess, text_embeddings, device)

    # Precompute for val
    val_output_dir = os.path.join(output_base_dir, 'val')
    precompute_clip_features(val_json, val_image_dir, val_output_dir, model, preprocess, text_embeddings, device)

    print("Precomputation complete!")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='clip', choices=['clip', 'siglip', 'cradio'])
    args = parser.parse_args()
    main(args)