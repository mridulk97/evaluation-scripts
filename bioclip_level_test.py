import open_clip
from PIL import Image
import requests
import torch
import json
import os

import os
import glob
from PIL import Image


import json
import pandas as pd
from tqdm import tqdm

# path = '/users/PAS0536/aminr8/TaxonomyGen/pre_pration/classified_images_final.json'
# path = '../datasets/iNaturalist_2021/val.json'
# path = '/users/PAS2136/mridul/ijcv/TaxaDiffusion/TaxaDiffusion/taxa_diffusion/datasets/subsets/subset_dataset_inat_200.json'
# path = '/projects/ml4science/DATASETS/iNaturalist/subset_inat_200_mapped.json'
path = '/home/mridul/code_bio_diffusion/evaluation-scripts/bioclip_level/subset_dataset_inat_200.json'
# path = '/fs/scratch/PAS0536/amin/iNaturalist_2021/train.json'
# Load the dataset from a JSON file
with open(path) as f:
    data = json.load(f)


# Load the model, preprocessors, and tokenizer
model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip')
tokenizer = open_clip.get_tokenizer('hf-hub:imageomics/bioclip')


# fish_taxonomy = {
#     'kingdom': {}
# }

# fish_path = "/users/PAS2136/mridul/ijcv/TaxaDiffusion/TaxaDiffusion/taxa_diffusion/datasets/fish_data/final.csv"
# fish_data = pd.read_csv(fish_path)
# for _, row in fish_data.iterrows():
#     kingdom = "1"
#     phylum = "1"
#     class_ = row['Class']
#     order = row['Order'] 
#     family = row['Family']
#     genus = row['Genus']
#     species = row['species'] if not pd.isna(row['species']) else 'any'

#     if kingdom not in fish_taxonomy['kingdom']:
#         fish_taxonomy['kingdom'][kingdom] = {}
    
#     if phylum not in fish_taxonomy['kingdom'][kingdom]:
#         fish_taxonomy['kingdom'][kingdom][phylum] = {}
    
#     if class_ not in fish_taxonomy['kingdom'][kingdom][phylum]:
#         fish_taxonomy['kingdom'][kingdom][phylum][class_] = {}
    
#     if order not in fish_taxonomy['kingdom'][kingdom][phylum][class_]:
#         fish_taxonomy['kingdom'][kingdom][phylum][class_][order] = {}
    
#     if family not in fish_taxonomy['kingdom'][kingdom][phylum][class_][order]:
#         fish_taxonomy['kingdom'][kingdom][phylum][class_][order][family] = {}
    
#     if genus not in fish_taxonomy['kingdom'][kingdom][phylum][class_][order][family]:
#         fish_taxonomy['kingdom'][kingdom][phylum][class_][order][family][genus] = []
    
#     fish_taxonomy['kingdom'][kingdom][phylum][class_][order][family][genus].append(species)

# Initialize taxonomy mappings
taxonomy = {
    'kingdom': {}
}

# Build the taxonomy hierarchy from the dataset
for category in data['categories']:
    kingdom = category['kingdom']
    phylum = category['phylum']
    class_ = category['class']
    order = category['order']
    family = category['family']
    genus = category['genus']
    species = category['specific_epithet']
    
    if kingdom not in taxonomy['kingdom']:
        taxonomy['kingdom'][kingdom] = {}
    
    if phylum not in taxonomy['kingdom'][kingdom]:
        taxonomy['kingdom'][kingdom][phylum] = {}
    
    if class_ not in taxonomy['kingdom'][kingdom][phylum]:
        taxonomy['kingdom'][kingdom][phylum][class_] = {}
    
    if order not in taxonomy['kingdom'][kingdom][phylum][class_]:
        taxonomy['kingdom'][kingdom][phylum][class_][order] = {}
    
    if family not in taxonomy['kingdom'][kingdom][phylum][class_][order]:
        taxonomy['kingdom'][kingdom][phylum][class_][order][family] = {}
    
    if genus not in taxonomy['kingdom'][kingdom][phylum][class_][order][family]:
        taxonomy['kingdom'][kingdom][phylum][class_][order][family][genus] = []
    
    taxonomy['kingdom'][kingdom][phylum][class_][order][family][genus].append(species)

# The taxonomy structure is now built


def get_keys_at_level(taxonomy, level):
    """
    Given a taxonomic level, return all distinct keys (names) at that level.
    
    Args:
    taxonomy (dict): The full taxonomy dictionary.
    level (str): The taxonomic level to search for (e.g., 'kingdom', 'phylum', 'class', 'order', 'family', 'genus').

    Returns:
    list: A list of unique names at the specified level.
    """
    keys_list = set()  # Use a set to avoid duplicates

    # Traverse the taxonomy tree and collect distinct keys at the given level
    if level == 'kingdom':
        keys_list.update(taxonomy['kingdom'].keys())
    
    elif level == 'phylum':
        for kingdom, phyla in taxonomy['kingdom'].items():
            keys_list.update(phyla.keys())
    
    elif level == 'class':
        for kingdom, phyla in taxonomy['kingdom'].items():
            for phylum, classes in phyla.items():
                keys_list.update(classes.keys())
    
    elif level == 'order':
        for kingdom, phyla in taxonomy['kingdom'].items():
            for phylum, classes in phyla.items():
                for class_, orders in classes.items():
                    keys_list.update(orders.keys())
    
    elif level == 'family':
        for kingdom, phyla in taxonomy['kingdom'].items():
            for phylum, classes in phyla.items():
                for class_, orders in classes.items():
                    for order_, families in orders.items():
                        keys_list.update(families.keys())
    
    elif level == 'genus':
        for kingdom, phyla in taxonomy['kingdom'].items():
            for phylum, classes in phyla.items():
                for class_, orders in classes.items():
                    for order_, families in orders.items():
                        for family, genera in families.items():
                            keys_list.update(genera.keys())

    elif level == 'specific_epithet' or level == 'species':  # This is the species level
        for kingdom, phyla in taxonomy['kingdom'].items():
            for phylum, classes in phyla.items():
                for class_, orders in classes.items():
                    for order_, families in orders.items():
                        for family, genera in families.items():
                            for genus, species in genera.items():
                                keys_list.update(species)

    keys_list = {item for item in keys_list if isinstance(item, str)}

    print(keys_list)

    return sorted(keys_list)

# Example usage:
# level = 'specific_epithet'
# families = get_keys_at_level(taxonomy, level)

# print(f"All distinct keys at the {level} level:")
# print(len(families))
# for family in families:
#     print(family)



def get_lineage_bottom_to_top(taxonomy, target_name, level, logging=None):
    # Recursive function to traverse bottom-up from any level to kingdom
    def traverse(kingdom, phylum, class_, order, family, genus, species):
        if species:
            return {
                'species': species,
                'genus': genus,
                'family': family,
                'order': order,
                'class': class_,
                'phylum': phylum,
                'kingdom': kingdom
            }
        if genus:
            return {
                'genus': genus,
                'family': family,
                'order': order,
                'class': class_,
                'phylum': phylum,
                'kingdom': kingdom
            }
        if family:
            return {
                'family': family,
                'order': order,
                'class': class_,
                'phylum': phylum,
                'kingdom': kingdom
            }
        if order:
            return {
                'order': order,
                'class': class_,
                'phylum': phylum,
                'kingdom': kingdom
            }
        if class_:
            return {
                'class': class_,
                'phylum': phylum,
                'kingdom': kingdom
            }
        if phylum:
            return {
                'phylum': phylum,
                'kingdom': kingdom
            }
        if kingdom:
            return {
                'kingdom': kingdom
            }

    # Searching based on level
    if level == 'species':
        for kingdom, phyla in taxonomy['kingdom'].items():
            for phylum, classes in phyla.items():
                for class_, orders in classes.items():
                    for order_, families in orders.items():
                        for family, genera in families.items():
                            for genus, species_list in genera.items():
                                if target_name in species_list:
                                    return traverse(kingdom, phylum, class_, order_, family, genus, target_name)
    
    elif level == 'genus':
        for kingdom, phyla in taxonomy['kingdom'].items():
            for phylum, classes in phyla.items():
                for class_, orders in classes.items():
                    for order_, families in orders.items():
                        for family, genera in families.items():
                            if target_name in genera:
                                return traverse(kingdom, phylum, class_, order_, family, target_name, None)
    
    elif level == 'family':
        for kingdom, phyla in taxonomy['kingdom'].items():
            for phylum, classes in phyla.items():
                for class_, orders in classes.items():
                    for order_, families in orders.items():
                        if target_name in families:
                            return traverse(kingdom, phylum, class_, order_, target_name, None, None)
    
    elif level == 'order':
        for kingdom, phyla in taxonomy['kingdom'].items():
            for phylum, classes in phyla.items():
                for class_, orders in classes.items():
                    if target_name in orders:
                        return traverse(kingdom, phylum, class_, target_name, None, None, None)
    
    elif level == 'class':
        for kingdom, phyla in taxonomy['kingdom'].items():
            for phylum, classes in phyla.items():
                if target_name in classes:
                    return traverse(kingdom, phylum, target_name, None, None, None, None)
    
    elif level == 'phylum':
        for kingdom, phyla in taxonomy['kingdom'].items():
            if target_name in phyla:
                return traverse(kingdom, target_name, None, None, None, None, None)
    
    elif level == 'kingdom':
        if target_name in taxonomy['kingdom']:
            return traverse(target_name, None, None, None, None, None, None)
    
    return {}


def load_mappings(mapping_file="condition_mappings.txt"):
    mappings = {
        'kingdom': {}, 'phylum': {}, 'class': {}, 
        'order': {}, 'family': {}, 'genus': {}, 
        'specific_epithet': {}
    }
    with open(mapping_file, 'r') as f:
        current_key = None
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line in mappings:
                current_key = line
            elif current_key:
                value, index = line.split(': ')
                mappings[current_key][value] = int(index)
    return mappings


def map_condition(category, condition_mappings):
    """Map condition values to integer indices with cascading None behavior."""
    conditions = {}
    conditions_list = []
    for key in condition_mappings.keys():
        if key in category:
            value = category[key]
            conditions[key] = condition_mappings[key].get(value, condition_mappings[key]['None'])
            conditions_list.append(conditions[key])
        else:
            conditions[key] = condition_mappings[key]['None']
            conditions_list.append(conditions[key])
    return conditions, conditions_list

# condition_mappings = load_mappings()
# category = {'genus': 'Ascia', 'family': 'Pieridae', 'order': 'Lepidoptera', 'class': 'Insecta', 'phylum': 'Arthropoda', 'kingdom': 'Animalia'}
# a, b = map_condition(category, condition_mappings)


def get_paths_at_level(taxonomy, level):
    """
    Recursively traverse the taxonomy structure to collect paths up to a given taxonomic level.
    
    Args:
    taxonomy (dict): The full taxonomy dictionary.
    level (int): The taxonomic level to retrieve paths for (1=kingdom, 2=phylum, ..., 7=species).

    Returns:
    list: A list of dictionaries, each representing a full path up to the given level.
    """
    paths = []

    def traverse(node, current_path, current_level):
        # Base case: if we've reached the target level, append the current path
        if current_level == level:
            paths.append(current_path.copy())
            return
        
        # Recursive case: continue traversing the tree
        if current_level == 1:  # We are at the 'kingdom' level
            for kingdom, phyla in node['kingdom'].items():
                traverse(phyla, {**current_path, 'kingdom': kingdom}, current_level + 1)
        
        elif current_level == 2:  # We are at the 'phylum' level
            for phylum, classes in node.items():
                traverse(classes, {**current_path, 'phylum': phylum}, current_level + 1)
        
        elif current_level == 3:  # We are at the 'class' level
            for class_, orders in node.items():
                traverse(orders, {**current_path, 'class': class_}, current_level + 1)
        
        elif current_level == 4:  # We are at the 'order' level
            for order, families in node.items():
                traverse(families, {**current_path, 'order': order}, current_level + 1)
        
        elif current_level == 5:  # We are at the 'family' level
            for family, genera in node.items():
                traverse(genera, {**current_path, 'family': family}, current_level + 1)
        
        elif current_level == 6:  # We are at the 'genus' level
            for genus, species_list in node.items():
                traverse(species_list, {**current_path, 'genus': genus}, current_level + 1)
        
        elif current_level == 7:  # We are at the 'species' level
            for species in node:
                paths.append({**current_path, 'species': species})

    # Start the traversal from the root at level 1 (kingdom)
    traverse(taxonomy, {}, 1)

    return paths


def load_images_from_directories(directories):
    print("Loading images from directories...")
    # Dictionary to store images with labels
    images_dict = {}

    # Iterate over each directory in the list
    for directory in directories:
        # Find all folders in the current directory that match the pattern
        for folder_name in os.listdir(directory):
            # Check if the folder name matches the pattern "sample_target_name_{label}"
            # if "sample_target_name_" in folder_name:
            if "" in folder_name:
                # Extract the label from the folder name
                # label = folder_name.split("_")[-1]
                # label = label.replace(" ", "/")

                # label = folder_name.replace("_", " ")
                label = folder_name
                
                # Create the full path to the folder
                # folder_path = os.path.join(directory, folder_name, 'level_4')
                folder_path = os.path.join(directory, folder_name,)
                
                # Check if it's a directory
                if os.path.isdir(folder_path):
                    # Initialize list for this label if it doesn't exist
                    if label not in images_dict:
                        images_dict[label] = []
                    
                    # Load all images with common extensions in this folder
                    for img_path in glob.glob(os.path.join(folder_path, "*")):
                        if img_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.gif')):
                            try:
                                image = Image.open(img_path).convert('RGB')  # Load and convert to RGB if necessary
                                images_dict[label].append(image)
                            except Exception as e:
                                print(f"Error loading image {img_path}: {e}")

    return images_dict


def calculate_clip_score(image, prompt):
    image = preprocess_val(image).unsqueeze(0)
    text = tokenizer([prompt])

    # Encode image and text features and normalize
    with torch.no_grad(), torch.cuda.amp.autocast():
        image_features = model.encode_image(image)
        text_features = model.encode_text(text)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        # Compute the similarity score for the single prompt
        score = (image_features @ text_features.T).item()
    
    # print(f"Cosine similarity score for the prompt '{prompt}':", score)
    return round(float(score * 100), 4)



# directories = ["/home/karimimonsefi.1/TaxonomyGen/output/v3_new_inat/v3_taxonomy_gen_osc_inf-2025-03-07T02-01-55/samples"]  # List of directories containing folders
directories = ['/scratch/bio_diffusion/ip-adapter_runs/samples/inat_mini/taxadiffusion_inat200_compare_340k']
# directories = ['/scratch/bio_diffusion/ip-adapter_runs/samples/inat_mini/inat_200_380k_level5_filtered']
images_dict = load_images_from_directories(directories)
# Set taxonomy cutoff (0=kingdom ... 6=species)
taxonomy_cut_off = 3

total_score = 0
total_number = 0


# Mapping from cutoff index to taxonomic level name
level_name_map = {
    0: 'kingdom',
    1: 'phylum',
    2: 'class',
    3: 'order',
    4: 'family',
    5: 'genus',
    6: 'species',
    # 6: 'specific_epithet',  # use 'specific_epithet' for get_lineage_bottom_to_top compatibility
}

# Automatically pick level_name from the mapping
level_name = level_name_map[taxonomy_cut_off]

for label, images in tqdm(images_dict.items()):

    # label = label.replace("_", " ")
    level_label = label.split("_")[taxonomy_cut_off + 1] # Adjusted for 0000 prefix index
    lineage = get_lineage_bottom_to_top(taxonomy, level_label, level_name, None)
    # if lineage is None: 
    #     label = label.replace("_", " ")
    #     lineage = get_lineage_bottom_to_top(taxonomyn, label, level_name, None)

    print(label)
    print(f"number of images are {len(images)}")
    print("-------")
    # breakpoint()

    conditions_list_name = [
        f"kingdom: {lineage['kingdom'] if 'kingdom' in lineage else 'None'}",
        f"phylum: {lineage['phylum'] if 'phylum' in lineage else 'None'}",
        f"class: {lineage['class'] if 'class' in lineage else 'None'}",
        f"order: {lineage['order'] if 'order' in lineage else 'None'}",
        f"family: {lineage['family'] if 'family' in lineage else 'None'}",
        f"genus: {lineage['genus'] if 'genus' in lineage else 'None'}",
        f"specific_epithet: {lineage['species'] if 'species' in lineage else 'None'}",
    ]
    # breakpoint()
    # prompt = "" + conditions_list_name[0]
    # if taxonomy_cut_off >= 1:
    #     prompt = prompt + " " + conditions_list_name[1]
    # if taxonomy_cut_off >= 2:
    #     prompt = prompt + " " + conditions_list_name[2]
    # if taxonomy_cut_off >= 3:
    #     prompt = prompt + " " + conditions_list_name[3]
    # if taxonomy_cut_off >= 4:
    #     prompt = prompt + " " + conditions_list_name[4]
    # if taxonomy_cut_off >= 5:
    #     prompt = prompt + " " + conditions_list_name[5]
    # if taxonomy_cut_off >= 6:
    #     prompt = prompt + " " + conditions_list_name[6]

    prompt = "" + lineage['kingdom'] if 'kingdom' in lineage else 'None'
    if taxonomy_cut_off >= 1:
        prompt = prompt + " " + lineage['phylum'] if 'phylum' in lineage else 'None'
    if taxonomy_cut_off >= 2:
        prompt = prompt + " " + lineage['class'] if 'class' in lineage else 'None'
    if taxonomy_cut_off >= 3:
        prompt = prompt + " " + lineage['order'] if 'order' in lineage else 'None'
    if taxonomy_cut_off >= 4:
        prompt = prompt + " " + lineage['family'] if 'family' in lineage else 'None'
    if taxonomy_cut_off >= 5:
        prompt = prompt + " " + lineage['genus'] if 'genus' in lineage else 'None'
    if taxonomy_cut_off >= 6:
        prompt = prompt + " " + lineage['species'] if 'species' in lineage else 'None'

    

    # breakpoint()
    for image in images:
        sd_clip_score = calculate_clip_score(image, prompt)
        total_number += 1
        total_score += sd_clip_score


print(total_score)
print(total_number)
print(total_score / total_number)
