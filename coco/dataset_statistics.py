import json

def calculate_label_statistics(file_paths):
    total_images = 0
    label_counts = None  # Will initialize once we read the first label array

    for file_path in file_paths:
        print(f"Loading data from {file_path}...")
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
        except FileNotFoundError:
            print(f"Warning: Could not find {file_path}. Skipping.")
            continue
            
        for image_id, sample in data.get('images', {}).items():
            labels = sample.get('labels', [])
            
            # Initialize the counter array on the very first image
            if label_counts is None:
                label_counts = [0] * len(labels)
                
            total_images += 1
            
            # Count the active labels (assuming 1 means active)
            for i, val in enumerate(labels):
                if val == 1:
                    label_counts[i] += 1

    # Print the final formatted output
    print("\n--- Final Label Statistics ---")
    if total_images == 0:
        print("No images found in the provided JSON files.")
        return

    rule_names = [
        "Signal and Ride",
        "Double Serving",
        "Herd Alone",
        "Dog or Car",
        "Three of a kind",
        "Car Majority",
        "Empty Seat",
        "Single Mode Traffic",
        "Personal Transport",
        "Surf Trip"
    ]

    for i, count in enumerate(label_counts):
        percentage = (count / total_images) * 100
        # Formatting to match your exact requested output: labels[0] - 2500/25000 - 10%
        # Using .2f for the percentage to keep it clean (e.g., 10.50%)
        print(f"{rule_names[i]} - {count}/{total_images} - {percentage:.2f}%")

if __name__ == '__main__':
    # Paths to your dataset JSONs
    train_json = '/workspaces/SpLiCE/coco/cocologic_train_final.json'
    val_json = '/workspaces/SpLiCE/coco/cocologic_test_final.json'
    
    # Process both files together to get complete dataset statistics
    calculate_label_statistics([train_json])
    calculate_label_statistics([val_json])