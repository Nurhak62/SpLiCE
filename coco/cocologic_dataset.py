import json
import os
from typing import Callable, Optional, Tuple

import torch
from PIL import Image
import numpy as np
from torch.utils.data import Dataset

# === GLOBAL CONFIG ===
# Thresholding method for CLIP concept activation.
# Options: "mean" or "percentile_80"
CLIP_THRESHOLD_METHOD = "percentile_80" 


class CocoLogicDataset(Dataset):
    """PyTorch dataset for COCOLogic JSON files.

    This dataset can return either:
      - category count vectors and rule label vectors
      - optionally image pixels with the same target labels
      - CLIP concept vectors (80-dim)
      - CLIP concept vectors augmented with logic features (86-dim)
    """

    def __init__(
        self,
        json_path: str,
        use_logic_augmented_features: bool = False,
        use_rule_components: bool = False,
        use_clip_features: bool = False,
        use_logic_augmented_clip: bool = False,
        debug: bool = False,
    ):
        with open(json_path, "r") as f:
            data = json.load(f)

        self.use_logic_augmented_features = use_logic_augmented_features
        self.use_rule_components = use_rule_components
        self.use_clip_features = use_clip_features
        self.use_logic_augmented_clip = use_logic_augmented_clip
        self.debug = debug
        self.clip_features_dir = None
        self._cached_clip_means = None
        # Initialize counters for logic feature activations
        self.logic_activation_counts = torch.zeros(6)  # One counter per logic rule
        self.track_logic_activations = False  # Flag to control counting
        if self.use_clip_features:
            if 'train' in json_path:
                self.clip_features_dir = '/workspaces/SpLiCE/coco/clip_features_rulabve_4/train'
                print(self.clip_features_dir)
            elif 'test' in json_path or 'val' in json_path:
                self.clip_features_dir = '/workspaces/SpLiCE/coco/clip_features_rulvce_4/val'
                print(self.clip_features_dir)
            else:
                raise ValueError("Cannot determine split from json_path")
            # Initialize means (will be lazily loaded via _get_clip_means())
            _ = self._get_clip_means()
        self.items = []
        self.debug_count = 0

        for image_id, sample in data["images"].items():
            categories = sample.get("categories")
            labels = sample.get("labels")
            file_name = sample.get("file_name")
            rule_components = sample.get("rule_components", [[] for _ in range(10)])

            if categories is None or labels is None:
                continue

            self.items.append(
                {
                    "image_id": image_id,
                    "categories": torch.tensor(categories, dtype=torch.float32),
                    "labels": torch.tensor(labels, dtype=torch.float32),
                    "rule_components": rule_components,
                    "file_name": file_name,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def encode_rule_components(self, rule_components):
        """
        Convert rule_components (list of lists) into a feature tensor.
        
        rule_components[i] is a list of positive component indices that matched for rule i.
        Returns a tensor of shape (10,) where each element indicates if at least one 
        component matched for that rule (binary: 1 if components matched, 0 otherwise).
        
        This essentially encodes whether each rule has at least one satisfied positive component.
        """
        component_features = torch.zeros(10, dtype=torch.float32)
        for rule_idx in range(10):
            # If the list is non-empty, at least one positive component matched
            if rule_idx == 2 or rule_idx == 4 or rule_idx == 5 or rule_idx == 9:
                continue
            if rule_idx < len(rule_components) and len(rule_components[rule_idx]) > 0:
                component_features[rule_idx] = 1# rule_components[rule_idx][0] 
        return component_features
        #TODO es soll nicht auf 1.0 gesetzt werden sondern der Wert aus rule_component genommen werden


    def augment_logic_features(self, counts_tensor):
        # DIE WAHREN INDIZES: Exaktes Mapping der raw COCO category_ids
        idx_person = 1
        idx_bicycle = 2
        idx_car = 3
        idx_motorcycle = 4
        idx_bus = 6
        idx_train = 7
        idx_truck = 8
        idx_traffic_light = 10
        
        idx_dog = 18
        idx_sheep = 20
        idx_cow = 21
        idx_elephant = 22
        
        idx_surfboard = 42
        idx_bottle = 44
        idx_cup = 47
        idx_bowl = 51
        idx_pizza = 59
        
        idx_chair = 62
        idx_couch = 63

        # Basis: Ist etwas vorhanden?
        binary_presence = (counts_tensor > 0).float()
        no_person = ~binary_presence[idx_person].bool()

        # Rule 1: Signal and Ride (Traffic light AND exactly one of bicycle, bus, train)
        has_traffic = binary_presence[idx_traffic_light].bool()
        sum_ride = binary_presence[idx_bicycle] + binary_presence[idx_bus] + binary_presence[idx_train]
        signal_ride = (has_traffic & (sum_ride == 1)).float()

        # Rule 2: Double Serving (Exactly two of bottle, cup, pizza)
        sum_food = binary_presence[idx_bottle] + binary_presence[idx_cup] + binary_presence[idx_pizza]
        double_serving = (sum_food == 2).float()

        # Rule 3: Herd Alone (2+ of same animal type, no person)
        has_herd = (counts_tensor[idx_cow] >= 2) | (counts_tensor[idx_elephant] >= 2) | (counts_tensor[idx_sheep] >= 2)
        herd_alone = (has_herd & no_person).float()

        # Rule 4: Dog or Car (XOR: exactly one of dog or car)
        sum_dog_car = binary_presence[idx_dog] + binary_presence[idx_car]
        dog_or_car = (sum_dog_car == 1).float()

        # Rule 5: Three of a kind (Exactly 3 bowls OR exactly 3 cups)
        three_bowls = counts_tensor[idx_bowl] == 3
        three_cups = counts_tensor[idx_cup] == 3
        three_of_kind = (three_bowls | three_cups).float()

        # Rule 6: Car Majority (Cars > trucks AND both appear at least once)
        car_majority = ((counts_tensor[idx_car] > counts_tensor[idx_truck]) & 
                        (counts_tensor[idx_car] > 0) & 
                        (counts_tensor[idx_truck] > 0)).float()

        # Rule 7: Empty Seat (Couch OR chair, AND no person)
        has_furniture = binary_presence[idx_chair].bool() | binary_presence[idx_couch].bool()
        empty_seat = (has_furniture & no_person).float()

        # Rule 8: Single Mode Traffic (Exactly ONE of bicycle, motorcycle, car, bus)
        sum_traffic = binary_presence[idx_bicycle] + binary_presence[idx_motorcycle] + binary_presence[idx_car] + binary_presence[idx_bus]
        single_mode = (sum_traffic == 1).float()

        # Rule 9: Personal Transport (Person AND exactly one of bicycle or car)
        sum_transport = binary_presence[idx_bicycle] + binary_presence[idx_car]
        personal_transport = (binary_presence[idx_person].bool() & (sum_transport == 1)).float()

        # Rule 10: Surf Trip (Same number of persons and surfboards, both > 0)
        surf_trip = ((counts_tensor[idx_person] == counts_tensor[idx_surfboard]) & 
                     (counts_tensor[idx_person] > 0)).float()

        # STACK IN EXAKTER REIHENFOLGE DER LABELS (Rule 1 bis 10)
        new_features = torch.stack([
            signal_ride,         # Label Index 0
            double_serving,      # Label Index 1
            herd_alone,          # Label Index 2
            dog_or_car,          # Label Index 3
            three_of_kind,       # Label Index 4
            car_majority,        # Label Index 5
            empty_seat,          # Label Index 6
            single_mode,         # Label Index 7
            personal_transport,  # Label Index 8
            surf_trip,           # Label Index 9
        ])

        return torch.cat([counts_tensor, new_features], dim=0)
    
    def _get_clip_means(self):
        """Compute CLIP concept thresholds from training data.
        
        Uses the global CLIP_THRESHOLD_METHOD to decide between mean and 80th percentile.
        
        Returns:
            Tensor of shape (80,) with threshold values for each CLIP concept.
        """
        if self._cached_clip_means is not None:
            return self._cached_clip_means

        # Use the train directory for threshold computation
        train_dir = '/workspaces/SpLiCE/coco/clip_features/train'
        
        # Fallback for paths outside standard workspace
        if not os.path.exists('/workspaces/SpLiCE'):
            base_dir = os.path.dirname(os.path.dirname(__file__))
            train_dir = os.path.join(base_dir, 'coco', 'clip_features', 'train')

        # Compute thresholds from training data
        print(f"Computing CLIP concept thresholds (method='{CLIP_THRESHOLD_METHOD}') from training data...")
        all_concepts = []
        if os.path.exists(train_dir):
            concept_files = sorted([f for f in os.listdir(train_dir) if f.endswith('.npy')])
            for f in concept_files:
                try:
                    all_concepts.append(np.load(os.path.join(train_dir, f)))
                except Exception as e:
                    print(f"Warning: Could not load {f}: {e}")
        
        if len(all_concepts) > 0:
            all_concepts = np.array(all_concepts)
            if CLIP_THRESHOLD_METHOD == "percentile_80":
                thresholds = np.percentile(all_concepts, 90, axis=0)
                print("a")
            else:  # default: "mean"
                thresholds = np.mean(all_concepts, axis=0)
                print("b")
            self._cached_clip_means = torch.from_numpy(thresholds).float()
        else:
            print(f"Warning: Could not find training features in {train_dir}. Using zeros.")
            self._cached_clip_means = torch.zeros(80).float()
        
        return self._cached_clip_means
    
    def add_logic_to_clip(self, clip_concepts):
        """Append logic constraints to the CLIP concept vector.
        
        Supports both single samples (80,) and batches (B, 80).
        
        Args:
            clip_concepts: Tensor of shape (80,) or (B, 80) with CLIP concept values.
        
        Returns:
            Augmented tensor of shape (86,) or (B, 86) with additional 6 logic features.
        """
        # Indices based on COCO class names
        idx_person = 0
        idx_bicycle = 1
        idx_car = 2
        idx_motorcycle = 3
        idx_bus = 5
        idx_train = 6
        idx_traffic_light = 9
        idx_bottle = 39
        idx_cup = 41
        idx_pizza = 53
        idx_dog = 16
        idx_chair = 56
        idx_couch = 57
        
        # Get means and ensure device match
        means = self._get_clip_means().to(clip_concepts.device)
        
        # SOFT LOGIC: Use continuous confidence scores instead of binary
        # Higher values = stronger evidence for the logic condition
        
        # Rule 1: Signal and Ride - traffic light confidence * max(ride confidence)
        traffic_conf = clip_concepts[..., idx_traffic_light] - means[idx_traffic_light]
        ride_conf = torch.max(clip_concepts[..., [idx_bicycle, idx_bus, idx_train]] - 
                             means[[idx_bicycle, idx_bus, idx_train]], dim=-1)[0]
        signal_ride = torch.relu(traffic_conf) * torch.relu(ride_conf)
        
        # Rule 2: Double Serving - sum of food confidences (continuous)
        food_confs = clip_concepts[..., [idx_bottle, idx_cup, idx_pizza]] - means[[idx_bottle, idx_cup, idx_pizza]]
        double_serving = torch.sum(torch.relu(food_confs), dim=-1) - 1.0  # Penalize for not having exactly 2
        
        # Rule 4: Dog or Car - XOR as continuous: |dog - car|
        dog_conf = clip_concepts[..., idx_dog] - means[idx_dog]
        car_conf = clip_concepts[..., idx_car] - means[idx_car]
        dog_or_car = torch.abs(dog_conf - car_conf)
        
        # Rule 7: Empty Seat - furniture confidence * (1 - person confidence)
        furniture_conf = torch.max(clip_concepts[..., [idx_chair, idx_couch]] - 
                                  means[[idx_chair, idx_couch]], dim=-1)[0]
        person_conf = clip_concepts[..., idx_person] - means[idx_person]
        empty_seat = torch.relu(furniture_conf) * torch.relu(-person_conf)
        
        # Rule 8: Single Mode Traffic - confidence of having exactly one transport
        transport_confs = clip_concepts[..., [idx_bicycle, idx_motorcycle, idx_car, idx_bus]] - \
                         means[[idx_bicycle, idx_motorcycle, idx_car, idx_bus]]
        transport_active = (transport_confs > 0).float()
        transport_count = torch.sum(transport_active, dim=-1)
        single_mode = torch.exp(-(transport_count - 1.0)**2)  # Gaussian peak at 1
        
        # Rule 9: Personal Transport - person confidence * exactly-one-transport confidence
        person_conf = clip_concepts[..., idx_person] - means[idx_person]
        transport_count = torch.sum((clip_concepts[..., [idx_bicycle, idx_car]] - 
                                    means[[idx_bicycle, idx_car]]) > 0, dim=-1).float()
        personal_transport = torch.relu(person_conf) * torch.exp(-(transport_count - 1.0)**2)
        
        # Stack logic features (dim=-1 handles both single and batch cases)
        logic_features = torch.stack([
            signal_ride,
            double_serving,
            dog_or_car,
            empty_seat,
            single_mode,
            personal_transport,
        ], dim=-1)
        
        # Normalize logic features to similar scale as CLIP (0-1 range)
        logic_features = torch.sigmoid(logic_features)
        
        # Accumulate activation counts for each logic rule if tracking is enabled
        if self.track_logic_activations:
            self.logic_activation_counts += logic_features.cpu()
        
        # Append to concept vector (dim=-1 handles both single and batch cases)
        return torch.cat([clip_concepts, logic_features], dim=-1)

    # def add_soft_logic_to_clip(self, clip_concepts, temperature=60.0):
    #     """Append soft logic constraints to the CLIP concept vector.
        
    #     Args:
    #         clip_concepts: Tensor of shape (80,) or (B, 80) with CLIP concept values.
    #         temperature: Scalar to stretch the cosine similarities. Higher = sharper binarization.
    #     """
    #     # Indices based on COCO class names
    #     idx_person = 0
    #     idx_bicycle = 1
    #     idx_car = 2
    #     idx_motorcycle = 3
    #     idx_bus = 5
    #     idx_train = 6
    #     idx_traffic_light = 9
    #     idx_bottle = 39
    #     idx_cup = 41
    #     idx_pizza = 53
    #     idx_dog = 16
    #     idx_chair = 56
    #     idx_couch = 57
        
    #     # Get means to center the sigmoid
    #     means = self._get_clip_means().to(clip_concepts.device)
        
    #     # Convert raw similarities to pseudo-probabilities [0, 1]
    #     # Temperature stretches the narrow CLIP similarities (usually ~0.2 - 0.3)
    #     probs = torch.sigmoid((clip_concepts - means) * temperature)
        
    #     # Extract individual probabilities
    #     p_person = probs[..., idx_person]
    #     p_bicycle = probs[..., idx_bicycle]
    #     p_car = probs[..., idx_car]
    #     p_motorcycle = probs[..., idx_motorcycle]
    #     p_bus = probs[..., idx_bus]
    #     p_train = probs[..., idx_train]
    #     p_traffic = probs[..., idx_traffic_light]
    #     p_bottle = probs[..., idx_bottle]
    #     p_cup = probs[..., idx_cup]
    #     p_pizza = probs[..., idx_pizza]
    #     p_dog = probs[..., idx_dog]
    #     p_chair = probs[..., idx_chair]
    #     p_couch = probs[..., idx_couch]

    #     # Helper for "NOT"
    #     def Not(p): return 1.0 - p

    #     # Rule 1: Signal and Ride: traffic light AND (bicycle OR bus OR train)
    #     # Probabilistic OR for 3 events: 1 - P(None of them happen)
    #     p_ride_or = 1.0 - (Not(p_bicycle) * Not(p_bus) * Not(p_train))
    #     signal_ride = p_traffic * p_ride_or
        
    #     # Rule 2: Double Serving: Exactly two of bottle, cup, pizza
    #     # (A AND B AND NOT C) OR (A AND NOT B AND C) OR (NOT A AND B AND C)
    #     double_serving = (p_bottle * p_cup * Not(p_pizza)) + \
    #                      (p_bottle * Not(p_cup) * p_pizza) + \
    #                      (Not(p_bottle) * p_cup * p_pizza)
        
    #     # Rule 4: Dog or Car: Either a dog or a car (XOR)
    #     # P(A XOR B) = P(A) + P(B) - 2*P(A)*P(B)
    #     dog_or_car = p_dog + p_car - (2.0 * p_dog * p_car)
        
    #     # Rule 7: Empty Seat: furniture (couch or chair) AND NOT person
    #     p_furniture = 1.0 - (Not(p_chair) * Not(p_couch))
    #     empty_seat = p_furniture * Not(p_person)
        
    #     # Rule 8: Single Mode Traffic: exactly one of bicycle, motorcycle, car, bus
    #     # Sum of (One is true AND all others are false)
    #     single_mode = (p_bicycle * Not(p_motorcycle) * Not(p_car) * Not(p_bus)) + \
    #                   (Not(p_bicycle) * p_motorcycle * Not(p_car) * Not(p_bus)) + \
    #                   (Not(p_bicycle) * Not(p_motorcycle) * p_car * Not(p_bus)) + \
    #                   (Not(p_bicycle) * Not(p_motorcycle) * Not(p_car) * p_bus)
        
    #     # Rule 9: Personal Transport: person AND exactly one of bicycle or car (XOR)
    #     p_bike_xor_car = p_bicycle + p_car - (2.0 * p_bicycle * p_car)
    #     personal_transport = p_person * p_bike_xor_car
        
    #     # Stack logic features
    #     logic_features = torch.stack([
    #         signal_ride,
    #         double_serving,
    #         dog_or_car,
    #         empty_seat,
    #         single_mode,
    #         personal_transport,
    #     ], dim=-1)
        
    #     return torch.cat([clip_concepts, logic_features], dim=-1)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        categories = item["categories"]
        labels = item["labels"]

        if self.use_clip_features:
            clip_file = os.path.join(self.clip_features_dir, f"{item['image_id']}.npy")
            categories = torch.from_numpy(np.load(clip_file)).float()
            if self.use_logic_augmented_clip:
                categories = self.add_logic_to_clip(categories)
        elif self.use_logic_augmented_features:
            categories = self.augment_logic_features(categories)

        if self.use_rule_components:
            rule_comp_features = self.encode_rule_components(item["rule_components"])
            # Append rule component features to the input
            categories = torch.cat([categories, rule_comp_features], dim=0)


        return categories, labels

    def get_logic_activation_stats(self, total_samples=None):
        """Get and print statistics about logic feature activations.
        
        Args:
            total_samples: Total number of samples processed. If None, uses the dataset length.
        
        Returns:
            Dictionary with activation counts and percentages.
        """
        if total_samples is None:
            total_samples = len(self)
        
        rule_names = [
            "Signal and Ride",
            "Double Serving", 
            "Dog or Car",
            "Empty Seat",
            "Single Mode Traffic",
            "Personal Transport"
        ]
        
        stats = {}
        print(f"\nLogic Feature Activation Statistics (out of {total_samples} samples):")
        for i, (count, name) in enumerate(zip(self.logic_activation_counts, rule_names)):
            percentage = (count / total_samples) * 100
            stats[name] = {"count": float(count), "percentage": float(percentage)}
            print(f"  {name}: {float(count):.2f} activations ({percentage:.2f}%)")
        
        return stats

    def reset_logic_activation_counts(self):
        """Reset the logic activation counters."""
        self.logic_activation_counts = torch.zeros(6)


def collate_cocologic(batch):
    """Collate function for CocoLogicDataset when returning only categories + labels."""
    categories = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.stack([item[1] for item in batch], dim=0)
    return categories, labels
# cd /workspaces/SpLiCE python coco/train_cocologic.py --model_type linear --use_rule_components --epochs 50