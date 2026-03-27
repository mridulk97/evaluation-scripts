import math
import os
import json
import glob
from pathlib import Path
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer, AutoConfig
from tqdm import tqdm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

def load_image(image_file, input_size=448, max_num=12):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values

def split_model(model_name):
    device_map = {}
    world_size = torch.cuda.device_count()
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    num_layers = config.llm_config.num_hidden_layers
    # Since the first GPU will be used for ViT, treat it as half a GPU.
    num_layers_per_gpu = math.ceil(num_layers / (world_size - 0.5))
    num_layers_per_gpu = [num_layers_per_gpu] * world_size
    num_layers_per_gpu[0] = math.ceil(num_layers_per_gpu[0] * 0.5)
    layer_cnt = 0
    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            device_map[f'language_model.model.layers.{layer_cnt}'] = i
            layer_cnt += 1
    device_map['vision_model'] = 0
    device_map['mlp1'] = 0
    device_map['language_model.model.tok_embeddings'] = 0
    device_map['language_model.model.embed_tokens'] = 0
    device_map['language_model.output'] = 0
    device_map['language_model.model.norm'] = 0
    device_map['language_model.model.rotary_emb'] = 0
    device_map['language_model.lm_head'] = 0
    device_map[f'language_model.model.layers.{num_layers - 1}'] = 0

    return device_map

def get_all_image_paths(root_dir):
    """Get all image paths organized by species folder."""
    image_paths = []
    species_folders = sorted([d for d in Path(root_dir).iterdir() if d.is_dir()])
    
    for species_folder in species_folders:
        images_in_folder = sorted(list(species_folder.glob('*.png')) + list(species_folder.glob('*.jpg')))
        image_paths.extend(images_in_folder)
    
    return image_paths

def process_images_in_batches(image_paths, model, tokenizer, batch_size=8, max_num=12, max_batches=None):
    """Process images in batches and return descriptions.
    
    Args:
        max_batches: If set, only process this many batches (for debugging)
    """
    results = {}
    generation_config = dict(max_new_tokens=512, do_sample=False, temperature=0.0)  # Deterministic
    
    # Limit number of batches if specified
    total_batches = len(range(0, len(image_paths), batch_size))
    if max_batches is not None:
        total_batches = min(max_batches, total_batches)
        print(f"DEBUG MODE: Processing only first {max_batches} batches (out of {len(range(0, len(image_paths), batch_size))} total)")
    
    # Process in batches
    batch_count = 0
    for i in tqdm(range(0, len(image_paths), batch_size), desc="Processing batches"):
        if max_batches is not None and batch_count >= max_batches:
            break
        batch_count += 1
        batch_paths = image_paths[i:i + batch_size]
        
        # Load all images in the batch
        pixel_values_list = []
        num_patches_list = []
        valid_paths = []
        
        for img_path in batch_paths:
            try:
                pixel_values = load_image(str(img_path), max_num=max_num).to(torch.bfloat16).cuda()
                pixel_values_list.append(pixel_values)
                num_patches_list.append(pixel_values.size(0))
                valid_paths.append(img_path)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                continue
        
        if not pixel_values_list:
            continue
        
        # Concatenate all pixel values
        pixel_values_batch = torch.cat(pixel_values_list, dim=0)
        
        # Create questions for batch
        questions = ['<image>\nDescribe this image in detail. Focus on the animal, its appearance, colors, and any distinctive features. You can ignore the background.'] * len(num_patches_list)
        # Batch inference
        # questions = [
        #     "<image>\nDescribe this image in detail. Focus on the main subject, its appearance, colors, and any distinctive features.",
        #     "You are a biologist describing organisms based strictly on what is visible in the image.",
        #     "Your goal is to produce a concise caption that highlights diagnostic, image-based traits.",
        #     "Focus primarily on anatomical structures (e.g., color, shape, pattern, texture, position).",
        #     "If clearly visible, you may mention substrate, scale cues, or explicit interactions.",
        #     "Use precise biological terminology. Avoid vague or generic words.\n",
        # ]
        # questions = questions * len(num_patches_list)
        # Batch inference
        try:
            responses = model.batch_chat(
                tokenizer, 
                pixel_values_batch,
                num_patches_list=num_patches_list,
                questions=questions,
                generation_config=generation_config
            )
            
            # Store results organized by class name
            for img_path, description in zip(valid_paths, responses):
                # Extract class name (parent folder name) and sample number
                class_name = img_path.parent.name
                # Extract sample number from filename (e.g., "sample00" -> "sample_0")
                filename = img_path.stem
                # Find the sample number in the filename
                if 'sample' in filename:
                    after = filename.split('sample')[-1]
                    if after.startswith('_'):
                        sample_key = filename          # already sample_001 format
                    else:
                        sample_key = f"sample_{int(after)}"  # sample00 -> sample_0
                else:
                    sample_key = filename
                
                # Initialize class dict if not exists
                if class_name not in results:
                    results[class_name] = {}
                
                results[class_name][sample_key] = description
                
        except Exception as e:
            print(f"Error in batch processing: {e}")
            # Fall back to individual processing
            for img_path, pixel_values in zip(valid_paths, pixel_values_list):
                try:
                    # question = '<image>\nDescribe this image in detail. Focus on the main subject, its appearance, colors, and any distinctive features.'
                    response = model.chat(tokenizer, pixel_values, question, generation_config)
                    
                    # Store result organized by class name
                    class_name = img_path.parent.name
                    filename = img_path.stem
                    if 'sample' in filename:
                        after = filename.split('sample')[-1]
                        if after.startswith('_'):
                            sample_key = filename
                        else:
                            sample_key = f"sample_{int(after)}"
                    else:
                        sample_key = filename
                    
                    if class_name not in results:
                        results[class_name] = {}
                    
                    results[class_name][sample_key] = response
                except Exception as e2:
                    print(f"Error processing {img_path}: {e2}")
                    class_name = img_path.parent.name
                    filename = img_path.stem
                    if 'sample' in filename:
                        after = filename.split('sample')[-1]
                        if after.startswith('_'):
                            sample_key = filename
                        else:
                            sample_key = f"sample_{int(after)}"
                    else:
                        sample_key = filename
                    
                    if class_name not in results:
                        results[class_name] = {}
                    
                    results[class_name][sample_key] = f"ERROR: {str(e2)}"
    
    return results

def main():
    # Set to use only one GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    # Configuration

    # root_dir = '/scratch/bio_diffusion/ip-adapter_runs/samples/inat_mini_birds_subset_levels_380k/level7'
    # output_file = '/scratch/bio_diffusion/ip-adapter_runs/samples/inat_mini_birds_subset_levels_380k/level7_SIMPLE.json'
    # root_dir = '/scratch/bio_diffusion/ip-adapter_runs/samples/inat_mini_birds_subset_levels_380k/subset_inat_120_mapped'
    # output_file = '/scratch/bio_diffusion/ip-adapter_runs/samples/inat_mini_birds_subset_levels_380k/subset_inat_120_mapped_SIMPLE.json'
    root_dir = '/scratch/bio_diffusion/ip-adapter_runs/samples/ECCV/TaxaBind/TaxaBind_tol-1m_4gpus_48hrs_epoch25_again'
    output_file = '/scratch/bio_diffusion/ip-adapter_runs/samples/ECCV/TaxaBind/TaxaBind_tol-1m_4gpus_48hrs_epoch25_again/_SIMPLE.json'
    # root_dir = '/projects/ml4science/DATASETS/iNaturalist/images/train_mini_birds_ALL'
    # output_file = '/projects/ml4science/DATASETS/iNaturalist/images/train_mini_birds_ALL_CAPTIONS_SIMPLE.json'
    batch_size = 128  # Adjust based on your GPU memory
    max_batches = None  # DEBUG: Process only first 5 batches, set to None for full processing
    
    print(f"Loading model...")
    path = 'OpenGVLab/InternVL3-8B'
    
    # Load model on single GPU with 8-bit quantization
    model = AutoModel.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        load_in_8bit=True,  # For single GPU
        low_cpu_mem_usage=True,
        use_flash_attn=True,
        trust_remote_code=True,
        device_map='auto'
    ).eval()
    
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
    print(f"Model loaded successfully!")
    
    # Get all image paths
    print(f"Scanning directory: {root_dir}")
    image_paths = get_all_image_paths(root_dir)
    print(f"Found {len(image_paths)} images")
    
    # Process images in batches
    print(f"Processing images in batches of {batch_size}...")
    results = process_images_in_batches(image_paths, model, tokenizer, batch_size=batch_size, max_batches=max_batches)
    
    # Save results to JSON
    print(f"Saving results to {output_file}...")
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Count total images processed
    total_images = sum(len(samples) for samples in results.values())
    print(f"Done! Processed {total_images} images across {len(results)} classes.")
    print(f"Results saved to: {output_file}")
    
    # Print sample results for debugging
    if results:
        print("\n" + "="*80)
        print("SAMPLE DESCRIPTIONS (first 3 classes):")
        print("="*80)
        for idx, (class_name, samples) in enumerate(list(results.items())[:3]):
            print(f"\n[{idx+1}] Class: {class_name}")
            print(f"    Number of samples: {len(samples)}")
            # Show first sample from this class
            first_sample = list(samples.items())[0]
            sample_key, description = first_sample
            print(f"    {sample_key}: {description[:150]}..." if len(description) > 150 else f"    {sample_key}: {description}")
        print("="*80)

if __name__ == "__main__":
    main()
