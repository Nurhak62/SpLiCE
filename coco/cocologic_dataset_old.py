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
        use_splice_features: bool = False,
        debug: bool = False,
        splice_features_dir: Optional[str] = None,
    ):
        with open(json_path, "r") as f:
            data = json.load(f)

        self.use_logic_augmented_features = use_logic_augmented_features
        self.use_rule_components = use_rule_components
        self.use_clip_features = use_clip_features
        self.use_logic_augmented_clip = use_logic_augmented_clip
        self.use_splice_features = use_splice_features
        self.debug = debug
        self.clip_features_dir = None
        self.splice_features_dir = None
        self._cached_clip_means = None
        self._cached_splice_means = None
        # Initialize counters for logic feature activations
        self.logic_activation_counts = torch.zeros(16)  # One counter per logic rule
        self.track_logic_activations = False  # Flag to control counting
        if self.use_clip_features:
            if 'train' in json_path:
                self.clip_features_dir = '/workspaces/SpLiCE/coco/siglip_features_80/train'
            elif 'test' in json_path or 'val' in json_path:
                self.clip_features_dir = '/workspaces/SpLiCE/coco/siglip_features_80/val'
            else:
                raise ValueError("Cannot determine split from json_path")
            # Initialize means (will be lazily loaded via _get_clip_means())
            _ = self._get_clip_means()
        print(self.clip_features_dir)
        if self.use_splice_features:
            if splice_features_dir is not None:
                if splice_features_dir.endswith('/train') or splice_features_dir.endswith('/val'):
                    self.splice_features_dir = splice_features_dir
                else:
                    split = 'train' if 'train' in json_path else 'val'
                    self.splice_features_dir = os.path.join(splice_features_dir, split)
            else:
                if 'train' in json_path:
                    self.splice_features_dir = '/workspaces/SpLiCE/coco/splice_features_bigrams/train'
                elif 'test' in json_path or 'val' in json_path:
                    self.splice_features_dir = '/workspaces/SpLiCE/coco/splice_features_bigrams/val'
                else:
                    raise ValueError("Cannot determine split from json_path")
        self.items = []
        self.debug_count = 0

        for image_id, sample in data["images"].items():
            categories = sample.get("categories")
            labels = sample.get("labels")
            file_name = sample.get("file_name")
            rule_components = sample.get("rule_components", [[] for _ in range(10)])
            negative_type = sample.get("negative_type", [0] * 10)

            if categories is None or labels is None:
                continue

            self.items.append(
                {
                    "image_id": image_id,
                    "categories": torch.tensor(categories, dtype=torch.float32),
                    "labels": torch.tensor(labels, dtype=torch.float32),
                    "negative_type": torch.tensor(negative_type, dtype=torch.float32),
                    "rule_components": rule_components,
                    "file_name": file_name,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    # def encode_rule_components(self, rule_components):
    #     """
    #     Convert rule_components (list of lists) into a feature tensor.
        
    #     rule_components[i] is a list of positive component indices that matched for rule i.
    #     Returns a tensor of shape (10,) where each element indicates if at least one 
    #     component matched for that rule (binary: 1 if components matched, 0 otherwise).
        
    #     This essentially encodes whether each rule has at least one satisfied positive component.
    #     """
    #     component_features = torch.zeros(10, dtype=torch.float32)
    #     for rule_idx in range(10):
    #         # If the list is non-empty, at least one positive component matched
    #         if rule_idx < len(rule_components) and len(rule_components[rule_idx]) > 0:
    #             component_features[rule_idx] = 1# rule_components[rule_idx][0] 
    #     return component_features
        # component_features = torch.zeros(10, dtype=torch.float32)
        # for rule_idx in range(10):
        #     # If the list is non-empty, at least one positive component matched
        #     if rule_idx == 2 or rule_idx == 4 or rule_idx == 5 or rule_idx == 9:
        #         continue
        #     if rule_idx < len(rule_components) and len(rule_components[rule_idx]) > 0:
        #         component_features[rule_idx] = rule_components[rule_idx][0] 
        # return component_features
    
    def encode_rule_components(self, rule_components):
        """
        Convert rule_components (list of lists) into a flat feature tensor representing 
        every individual positive component (P1, P2, etc.) across all rules.
        
        Returns a tensor of shape (23,) where each element indicates if a specific 
        component matched (binary: 1 if active, 0 otherwise).
        """
        
        # Define how many positive components exist for each rule (Rules 1 to 10)
        p_counts = [3, 3, 3, 2, 2, 1, 2, 4, 2, 1]
        
        # Calculate the starting index (offset) for each rule in the 23-dim vector
        offsets = [0]
        for count in p_counts[:-1]:
            offsets.append(offsets[-1] + count)
            
        # offsets will be: [0, 3, 6, 9, 11, 13, 14, 16, 20, 22]
        
        total_components = sum(p_counts) # 23
        component_features = torch.zeros(total_components, dtype=torch.float32)
        
        for rule_idx in range(10):
            # Optional: Keep your skip logic if you still want to ignore certain rules entirely
            # if rule_idx in {2, 4, 5, 9}: 
            #     continue
                
            # Check if we have rule components for this index and if the list is not empty
            if rule_idx < len(rule_components) and len(rule_components[rule_idx]) > 0:
                
                rule_offset = offsets[rule_idx]
                active_comps = rule_components[rule_idx]
                
                for comp in active_comps:
                    # The data uses 1-based indexing for components (e.g., [1] means P1)
                    # We subtract 1 to get the 0-based index for our tensor
                    comp_index = comp - 1 
                    
                    # Calculate the global position in the size-23 vector
                    global_index = rule_offset + comp_index
                    
                    # Safety check to ensure we don't write out of bounds 
                    # (e.g., if the data accidentally claims P4 for Rule 1)
                    if comp_index < p_counts[rule_idx]:
                        component_features[global_index] = 1.0
                        
        return component_features
        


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
        train_dir = '/workspaces/SpLiCE/coco/siglip_features_80/train' # ABC
        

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
                thresholds = np.percentile(all_concepts, 80, axis=0)
                print("a")
            elif CLIP_THRESHOLD_METHOD == "percentile_90":
                thresholds = np.percentile(all_concepts, 90, axis=0)
            else:  # default: "mean"
                thresholds = np.mean(all_concepts, axis=0)
                print("b")


            self._cached_clip_means = torch.from_numpy(thresholds).float()
            self._cached_clip_mins = torch.from_numpy(np.min(all_concepts, axis=0)).float()
            self._cached_clip_maxs = torch.from_numpy(np.max(all_concepts, axis=0)).float()

        else:
            print(f"Warning: Could not find training features in {train_dir}. Using zeros.")
            self._cached_clip_means = torch.zeros(80).float()
            self._cached_clip_mins = torch.zeros(80).float()
            self._cached_clip_maxs = torch.ones(80).float()
        
        return self._cached_clip_means

    def _get_splice_means(self):
        """Compute SpLiCE concept thresholds from training data.
        
        Uses the global CLIP_THRESHOLD_METHOD to decide between mean and 80th percentile.
        
        Returns:
            Tensor of shape (80,) with threshold values for each SpLiCE concept.
        """
        if self._cached_splice_means is not None:
            return self._cached_splice_means

        # Use the train directory for threshold computation
        if self.splice_features_dir is not None:
            train_dir = self.splice_features_dir.replace('/val', '/train')
        else:
            train_dir = '/workspaces/SpLiCE/coco/splice_features_bigrams/train'
            # Fallback for paths outside standard workspace
            if not os.path.exists('/workspaces/SpLiCE'):
                base_dir = os.path.dirname(os.path.dirname(__file__))
                train_dir = os.path.join(base_dir, 'coco', 'splice_features_bigrams', 'train')

        # Compute thresholds from training data
        print(f"Computing SpLiCE concept thresholds (method='{CLIP_THRESHOLD_METHOD}') from training data...")
        all_concepts = []
        if os.path.exists(train_dir):
            concept_files = sorted([f for f in os.listdir(train_dir) if f.endswith('.pth')])
            for f in concept_files:
                try:
                    emb = torch.load(os.path.join(train_dir, f), map_location='cpu')
                    all_concepts.append(emb.numpy())
                except Exception as e:
                    print(f"Warning: Could not load {f}: {e}")
        
        if len(all_concepts) > 0:
            all_concepts = np.array(all_concepts)
            if CLIP_THRESHOLD_METHOD == "percentile_80":
                thresholds = np.percentile(all_concepts, 80, axis=0)
            else:  # default: "mean"
                thresholds = np.mean(all_concepts, axis=0)

            self._cached_splice_means = torch.from_numpy(thresholds).float()
            self._cached_clip_mins = torch.from_numpy(np.min(all_concepts, axis=0)).float()
            self._cached_clip_maxs = torch.from_numpy(np.max(all_concepts, axis=0)).float()
        else:
            print(f"Warning: Could not find training features in {train_dir}. Using zeros.")
            self._cached_splice_means = torch.zeros(80).float()
            self._cached_clip_mins = torch.zeros(80).float()
            self._cached_clip_maxs = torch.ones(80).float()
        
        return self._cached_splice_means



    
    # def add_logic_to_clip(self, clip_concepts):
    #     """Append logic constraints to the CLIP concept vector.
        
    #     Supports both single samples (80,) and batches (B, 80).
        
    #     Args:
    #         clip_concepts: Tensor of shape (80,) or (B, 80) with CLIP concept values.
        
    #     Returns:
    #         Augmented tensor of shape (86,) or (B, 86) with additional 6 logic features.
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
        
    #     # Get means and ensure device match
    #     means = self._get_clip_means().to(clip_concepts.device)
        
    #     # Determine active concepts: value > mean (works for both single and batch)
    #     active = clip_concepts > means
        
    #     # Rule 1: Signal and Ride: traffic light and one of: bicycle, bus, train
    #     signal_ride = active[..., idx_traffic_light] & (active[..., idx_bicycle] | active[..., idx_bus] | active[..., idx_train])
        
    #     # Rule 2: Double Serving: Exactly two of: bottle, cup, pizza
    #     food_sum = active[..., idx_bottle].int() + active[..., idx_cup].int() + active[..., idx_pizza].int()
    #     double_serving = food_sum == 2
        
    #     # Rule 4: Dog or Car: Either a dog or a car (XOR)
    #     dog_or_car_sum = active[..., idx_dog].int() + active[..., idx_car].int()
    #     dog_or_car = dog_or_car_sum == 1
        
    #     # Rule 7: Empty Seat: furniture (couch or chair) and no person
    #     has_furniture = active[..., idx_chair] | active[..., idx_couch]
    #     empty_seat = has_furniture & ~active[..., idx_person]
        
    #     # Rule 8: Single Mode Traffic: exactly one of: bicycle, motorcycle, car, bus
    #     traffic_sum = (active[..., idx_bicycle].int() + active[..., idx_motorcycle].int() + 
    #                    active[..., idx_car].int() + active[..., idx_bus].int())
    #     single_mode = traffic_sum == 1
        
    #     # Rule 9: Personal Transport: person and either bicycle or car (but not both)
    #     transport_sum = active[..., idx_bicycle].int() + active[..., idx_car].int()
    #     personal_transport = active[..., idx_person] & (transport_sum == 1)
        
    #     # Stack logic features (dim=-1 handles both single and batch cases)
    #     logic_features = torch.stack([
    #         signal_ride.float(),
    #         double_serving.float(),
    #         dog_or_car.float(),
    #         empty_seat.float(),
    #         single_mode.float(),
    #         personal_transport.float(),
    #     ], dim=-1)
        
    #     # Accumulate activation counts for each logic rule if tracking is enabled
    #     if self.track_logic_activations:
    #         self.logic_activation_counts += logic_features.cpu()
        
    #     # Append to concept vector (dim=-1 handles both single and batch cases)
    #     return torch.cat([clip_concepts, logic_features], dim=-1)
    

    # ABC
    # def add_logic_to_clip(self, clip_concepts):
    #         """Append logic constraints to the CLIP concept vector.
            
    #         Supports both single samples (80,) and batches (B, 80).
            
    #         Args:
    #             clip_concepts: Tensor of shape (80,) or (B, 80) with CLIP concept values.
            
    #         Returns:
    #             Augmented tensor of shape (96,) or (B, 96) with additional 16 logic component features.
    #         """
    #         # Indices based on COCO class names
    #         idx_person = 0
    #         idx_bicycle = 1
    #         idx_car = 2
    #         idx_motorcycle = 3
    #         idx_bus = 5
    #         idx_train = 6
    #         idx_traffic_light = 9
    #         idx_bottle = 39
    #         idx_cup = 41
    #         idx_pizza = 53
    #         idx_dog = 16
    #         idx_chair = 56
    #         idx_couch = 57

    #         means = self._get_clip_means().to(clip_concepts.device)
            
    #         # Determine active concepts: value > mean (works for both single and batch)
    #         active = clip_concepts > means
            
    #         # Rule 1: Signal and Ride (3 components)
    #         r1_p1 = active[..., idx_traffic_light] & active[..., idx_bicycle]
    #         r1_p2 = active[..., idx_traffic_light] & active[..., idx_bus]
    #         r1_p3 = active[..., idx_traffic_light] & active[..., idx_train]
            
    #         # Rule 2: Double Serving (3 components, exactly 2 present means the 3rd must be False)
    #         r2_p1 = active[..., idx_bottle] & active[..., idx_cup] & ~active[..., idx_pizza]
    #         r2_p2 = active[..., idx_bottle] & ~active[..., idx_cup] & active[..., idx_pizza]
    #         r2_p3 = ~active[..., idx_bottle] & active[..., idx_cup] & active[..., idx_pizza]
            
    #         # Rule 4: Dog or Car (2 components, XOR)
    #         r4_p1 = active[..., idx_dog] & ~active[..., idx_car]
    #         r4_p2 = ~active[..., idx_dog] & active[..., idx_car]
            
    #         # Rule 7: Empty Seat (2 components)
    #         r7_p1 = active[..., idx_couch] & ~active[..., idx_person]
    #         r7_p2 = active[..., idx_chair] & ~active[..., idx_person]
            
    #         # Rule 8: Single Mode Traffic (4 components, exactly 1 present)
    #         # Helper masks to ensure the *other* 3 vehicles are absent
    #         no_motor_car_bus = ~active[..., idx_motorcycle] & ~active[..., idx_car] & ~active[..., idx_bus]
    #         no_bike_car_bus = ~active[..., idx_bicycle] & ~active[..., idx_car] & ~active[..., idx_bus]
    #         no_bike_motor_bus = ~active[..., idx_bicycle] & ~active[..., idx_motorcycle] & ~active[..., idx_bus]
    #         no_bike_motor_car = ~active[..., idx_bicycle] & ~active[..., idx_motorcycle] & ~active[..., idx_car]
            
    #         r8_p1 = active[..., idx_bicycle] & no_motor_car_bus
    #         r8_p2 = active[..., idx_motorcycle] & no_bike_car_bus
    #         r8_p3 = active[..., idx_car] & no_bike_motor_bus
    #         r8_p4 = active[..., idx_bus] & no_bike_motor_car
            
    #         # Rule 9: Personal Transport (2 components, person AND (bike XOR car))
    #         r9_p1 = active[..., idx_person] & active[..., idx_bicycle] & ~active[..., idx_car]
    #         r9_p2 = active[..., idx_person] & ~active[..., idx_bicycle] & active[..., idx_car]
            
    #         # Stack all 16 logic features (dim=-1 handles both single and batch cases)
    #         logic_features = torch.stack([
    #             r1_p1.float(), r1_p2.float(), r1_p3.float(),             # Rule 1
    #             r2_p1.float(), r2_p2.float(), r2_p3.float(),             # Rule 2
    #             r4_p1.float(), r4_p2.float(),                            # Rule 4
    #             r7_p1.float(), r7_p2.float(),                            # Rule 7
    #             r8_p1.float(), r8_p2.float(), r8_p3.float(), r8_p4.float(), # Rule 8
    #             r9_p1.float(), r9_p2.float()                             # Rule 9
    #         ], dim=-1)
    #         # logic_features = torch.stack([
    #         #     r1_p1.float(), r1_p2.float(), r1_p3.float(),
    #         # ], dim=-1)
                
    #         # Append to concept vector (dim=-1 handles both single and batch cases)
    #         return torch.cat([clip_concepts, logic_features], dim=-1)
    # ABC

    def add_logic_to_clip(self, clip_concepts):
            """Append logic constraints to the CLIP concept vector.
            
            Supports both single samples (80,) and batches (B, 80).
            
            Args:
                clip_concepts: Tensor of shape (80,) or (B, 80) with CLIP concept values.
            
            Returns:
                Augmented tensor of shape (96,) or (B, 96) with additional 16 logic component features.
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
            if self.use_splice_features:
                means = torch.zeros_like(clip_concepts)
            else:
                means = self._get_clip_means().to(clip_concepts.device)
            
            # Determine active concepts: value > mean (works for both single and batch)
            active = clip_concepts > means
            
            # Rule 1: Signal and Ride (3 components)
            r1_p1 = active[..., idx_traffic_light] & active[..., idx_bicycle]
            r1_p2 = active[..., idx_traffic_light] & active[..., idx_bus]
            r1_p3 = active[..., idx_traffic_light] & active[..., idx_train]
            
            # Rule 2: Double Serving (3 components, exactly 2 present means the 3rd must be False)
            r2_p1 = active[..., idx_bottle] & active[..., idx_cup] & ~active[..., idx_pizza]
            r2_p2 = active[..., idx_bottle] & ~active[..., idx_cup] & active[..., idx_pizza]
            r2_p3 = ~active[..., idx_bottle] & active[..., idx_cup] & active[..., idx_pizza]
            
            # Rule 4: Dog or Car (2 components, XOR)
            r4_p1 = active[..., idx_dog] & ~active[..., idx_car]
            r4_p2 = ~active[..., idx_dog] & active[..., idx_car]
            
            # Rule 7: Empty Seat (2 components)
            r7_p1 = active[..., idx_couch] & ~active[..., idx_person]
            r7_p2 = active[..., idx_chair] & ~active[..., idx_person]
            
            # Rule 8: Single Mode Traffic (4 components, exactly 1 present)
            # Helper masks to ensure the *other* 3 vehicles are absent
            no_motor_car_bus = ~active[..., idx_motorcycle] & ~active[..., idx_car] & ~active[..., idx_bus]
            no_bike_car_bus = ~active[..., idx_bicycle] & ~active[..., idx_car] & ~active[..., idx_bus]
            no_bike_motor_bus = ~active[..., idx_bicycle] & ~active[..., idx_motorcycle] & ~active[..., idx_bus]
            no_bike_motor_car = ~active[..., idx_bicycle] & ~active[..., idx_motorcycle] & ~active[..., idx_car]
            
            r8_p1 = active[..., idx_bicycle] & no_motor_car_bus
            r8_p2 = active[..., idx_motorcycle] & no_bike_car_bus
            r8_p3 = active[..., idx_car] & no_bike_motor_bus
            r8_p4 = active[..., idx_bus] & no_bike_motor_car
            
            # Rule 9: Personal Transport (2 components, person AND (bike XOR car))
            r9_p1 = active[..., idx_person] & active[..., idx_bicycle] & ~active[..., idx_car]
            r9_p2 = active[..., idx_person] & ~active[..., idx_bicycle] & active[..., idx_car]
            
            # Stack all 16 logic features (dim=-1 handles both single and batch cases)
            logic_features = torch.stack([
                r1_p1.float(), r1_p2.float(), r1_p3.float(),             # Rule 1
                r2_p1.float(), r2_p2.float(), r2_p3.float(),             # Rule 2
                r4_p1.float(), r4_p2.float(),                            # Rule 4
                r7_p1.float(), r7_p2.float(),                            # Rule 7
                r8_p1.float(), r8_p2.float(), r8_p3.float(), r8_p4.float(), # Rule 8
                r9_p1.float(), r9_p2.float()                             # Rule 9
            ], dim=-1)
            
            # Accumulate activation counts for each logic component if tracking is enabled
            if self.track_logic_activations:
                # Note: if previously initialized as zeros(6), this needs to be updated to zeros(16) in your __init__
                self.logic_activation_counts += logic_features.cpu()
                
            # Append to concept vector (dim=-1 handles both single and batch cases)
            return torch.cat([clip_concepts, logic_features], dim=-1)

    # def add_logic_to_clip(self, clip_concepts):
    #     # Indices based on COCO class names
    #     # idx_person = 0
    #     # idx_bicycle = 1
    #     # idx_car = 2
    #     # idx_motorcycle = 3
    #     # idx_bus = 5
    #     # idx_train = 6
    #     # idx_traffic_light = 9
    #     # idx_bottle = 39
    #     # idx_cup = 41
    #     # idx_pizza = 53
    #     # idx_dog = 16
    #     # idx_chair = 56
    #     # idx_couch = 57
        
    #     idx_person = 14352
    #     idx_bicycle = 14293
    #     idx_car = 14947
    #     idx_motorcycle = 14414
    #     idx_bus = 14433
    #     idx_train = 14605
    #     idx_traffic_light = 3394
    #     idx_bottle = 14621
    #     idx_cup = 14663
    #     idx_pizza = 13811
    #     idx_dog = 14890
    #     idx_chair = 14809
    #     idx_couch = 13572
        
    #     # means = self._get_clip_means().to(clip_concepts.device)
    #     if self.use_splice_features:
    #         means = torch.zeros_like(clip_concepts)
    #     else:
    #         means = self._get_clip_means().to(clip_concepts.device)

    #     # Fetch the global min/max we cached in _get_clip_means
    #     global_mins = self._cached_clip_mins.to(clip_concepts.device)
    #     global_maxs = self._cached_clip_maxs.to(clip_concepts.device)
        
    #     active = clip_concepts > means

    #     def get_global_val(mask, *idxs):
    #         """Helper: assigns the global maximum of the involved concepts if active, else global minimum."""
    #         # Find the highest/lowest possible value among these specific concepts globally
    #         c_max = max([global_maxs[i].item() for i in idxs])
    #         c_min = min([global_mins[i].item() for i in idxs])
            
    #         # Create tensors of matching shape to fill based on the mask
    #         max_tensor = torch.full_like(mask, c_max, dtype=torch.float32)
    #         min_tensor = torch.full_like(mask, c_min, dtype=torch.float32)
            
    #         return torch.where(mask, max_tensor, min_tensor)
        
    #     # Rule 1: Signal and Ride (3 components)
    #     r1_p1_mask = active[..., idx_traffic_light] & active[..., idx_bicycle]
    #     r1_p1 = get_global_val(r1_p1_mask, idx_traffic_light, idx_bicycle)

    #     r1_p2_mask = active[..., idx_traffic_light] & active[..., idx_bus]
    #     r1_p2 = get_global_val(r1_p2_mask, idx_traffic_light, idx_bus)

    #     r1_p3_mask = active[..., idx_traffic_light] & active[..., idx_train]
    #     r1_p3 = get_global_val(r1_p3_mask, idx_traffic_light, idx_train)
        
    #     # Rule 2: Double Serving (3 components)
    #     r2_p1_mask = active[..., idx_bottle] & active[..., idx_cup] & ~active[..., idx_pizza]
    #     r2_p1 = get_global_val(r2_p1_mask, idx_bottle, idx_cup, idx_pizza)

    #     r2_p2_mask = active[..., idx_bottle] & ~active[..., idx_cup] & active[..., idx_pizza]
    #     r2_p2 = get_global_val(r2_p2_mask, idx_bottle, idx_cup, idx_pizza)

    #     r2_p3_mask = ~active[..., idx_bottle] & active[..., idx_cup] & active[..., idx_pizza]
    #     r2_p3 = get_global_val(r2_p3_mask, idx_bottle, idx_cup, idx_pizza)
        
    #     # Rule 4: Dog or Car (2 components)
    #     r4_p1_mask = active[..., idx_dog] & ~active[..., idx_car]
    #     r4_p1 = get_global_val(r4_p1_mask, idx_dog, idx_car)

    #     r4_p2_mask = ~active[..., idx_dog] & active[..., idx_car]
    #     r4_p2 = get_global_val(r4_p2_mask, idx_dog, idx_car)
        
    #     # Rule 7: Empty Seat (2 components)
    #     r7_p1_mask = active[..., idx_couch] & ~active[..., idx_person]
    #     r7_p1 = get_global_val(r7_p1_mask, idx_couch, idx_person)

    #     r7_p2_mask = active[..., idx_chair] & ~active[..., idx_person]
    #     r7_p2 = get_global_val(r7_p2_mask, idx_chair, idx_person)
        
    #     # Rule 8: Single Mode Traffic (4 components)
    #     no_motor_car_bus = ~active[..., idx_motorcycle] & ~active[..., idx_car] & ~active[..., idx_bus]
    #     no_bike_car_bus = ~active[..., idx_bicycle] & ~active[..., idx_car] & ~active[..., idx_bus]
    #     no_bike_motor_bus = ~active[..., idx_bicycle] & ~active[..., idx_motorcycle] & ~active[..., idx_bus]
    #     no_bike_motor_car = ~active[..., idx_bicycle] & ~active[..., idx_motorcycle] & ~active[..., idx_car]
        
    #     r8_p1_mask = active[..., idx_bicycle] & no_motor_car_bus
    #     r8_p1 = get_global_val(r8_p1_mask, idx_bicycle, idx_motorcycle, idx_car, idx_bus)

    #     r8_p2_mask = active[..., idx_motorcycle] & no_bike_car_bus
    #     r8_p2 = get_global_val(r8_p2_mask, idx_bicycle, idx_motorcycle, idx_car, idx_bus)

    #     r8_p3_mask = active[..., idx_car] & no_bike_motor_bus
    #     r8_p3 = get_global_val(r8_p3_mask, idx_bicycle, idx_motorcycle, idx_car, idx_bus)

    #     r8_p4_mask = active[..., idx_bus] & no_bike_motor_car
    #     r8_p4 = get_global_val(r8_p4_mask, idx_bicycle, idx_motorcycle, idx_car, idx_bus)
        
    #     # Rule 9: Personal Transport (2 components)
    #     r9_p1_mask = active[..., idx_person] & active[..., idx_bicycle] & ~active[..., idx_car]
    #     r9_p1 = get_global_val(r9_p1_mask, idx_person, idx_bicycle, idx_car)

    #     r9_p2_mask = active[..., idx_person] & ~active[..., idx_bicycle] & active[..., idx_car]
    #     r9_p2 = get_global_val(r9_p2_mask, idx_person, idx_bicycle, idx_car)
        
    #     logic_features = torch.stack([
    #         r1_p1, r1_p2, r1_p3,                # Rule 1
    #         r2_p1, r2_p2, r2_p3,                # Rule 2
    #         r4_p1, r4_p2,                       # Rule 4
    #         r7_p1, r7_p2,                       # Rule 7
    #         r8_p1, r8_p2, r8_p3, r8_p4,         # Rule 8
    #         r9_p1, r9_p2                        # Rule 9
    #     ], dim=-1)
        
    #     if self.track_logic_activations:
    #         # We track using the boolean masks, not the continuous values
    #         activation_masks = torch.stack([
    #             r1_p1_mask, r1_p2_mask, r1_p3_mask,
    #             r2_p1_mask, r2_p2_mask, r2_p3_mask,
    #             r4_p1_mask, r4_p2_mask,
    #             r7_p1_mask, r7_p2_mask,
    #             r8_p1_mask, r8_p2_mask, r8_p3_mask, r8_p4_mask,
    #             r9_p1_mask, r9_p2_mask
    #         ], dim=-1)
    #         self.logic_activation_counts += activation_masks.float().cpu()
            
    #     return torch.cat([clip_concepts, logic_features], dim=-1)
    

    def __getitem__(self, idx: int):
        item = self.items[idx]
        categories = item["categories"]
        labels = item["labels"]
        negative_type = item["negative_type"]

        if self.use_splice_features:
            splice_file = os.path.join(self.splice_features_dir, f"{item['image_id']}.pth")
            categories = torch.load(splice_file, map_location='cpu').float()
            if self.use_logic_augmented_clip:
                categories = self.add_logic_to_clip(categories)

            # print(f"Non-zero concepts: {(categories > 0).sum().item()}")  # temporary debug

            if self.use_logic_augmented_clip:
                categories = self.add_logic_to_clip(categories)
        elif self.use_clip_features:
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


        return categories, labels, negative_type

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
            stats[name] = {"count": int(count), "percentage": float(percentage)}
            print(f"  {name}: {int(count)} activations ({percentage:.2f}%)")
        
        return stats

    def reset_logic_activation_counts(self):
        """Reset the logic activation counters."""
        self.logic_activation_counts = torch.zeros(16)


def collate_cocologic(batch):
    """Collate function for CocoLogicDataset when returning categories + labels + negative_type."""
    categories = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.stack([item[1] for item in batch], dim=0)
    neg_types = torch.stack([item[2] for item in batch], dim=0)

    return categories, labels, neg_types
# cd /workspaces/SpLiCE python coco/train_cocologic.py --model_type linear --use_rule_components --epochs 50