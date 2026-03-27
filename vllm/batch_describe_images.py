"""
Batch Image Description Generator using InternVL3 Model

This script processes images in batches using the InternVL3 vision-language model
to generate detailed descriptions. Images are organized by class/species folders,
and results are saved in a structured JSON format.
"""

import os
import json
import argparse
from pathlib import Path
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size):
    """Build image transformation pipeline."""
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    """Find the closest aspect ratio from target ratios."""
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
    """
    Dynamically preprocess image into multiple tiles based on aspect ratio.
    
    Args:
        image: PIL Image object
        min_num: Minimum number of tiles
        max_num: Maximum number of tiles
        image_size: Size of each tile
        use_thumbnail: Whether to append a thumbnail of the full image
    
    Returns:
        List of processed image tiles
    """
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
    """Load and preprocess an image for the model."""
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values

def get_all_image_paths(root_dir):
    """Get all image paths organized by species folder."""
    image_paths = []
    species_folders = sorted([d for d in Path(root_dir).iterdir() if d.is_dir()])
    
    for species_folder in species_folders:
        images_in_folder = sorted(list(species_folder.glob('*.png')) + list(species_folder.glob('*.jpg')))
        image_paths.extend(images_in_folder)
    
    return image_paths

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Batch process images using InternVL3 model and generate descriptions.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Path to directory containing image folders (species/class folders)'
    )
    parser.add_argument(
        '--output_file',
        type=str,
        required=True,
        help='Path to output JSON file for descriptions'
    )
    
    # Model arguments
    parser.add_argument(
        '--model_name',
        type=str,
        default='OpenGVLab/InternVL3-8B',
        help='HuggingFace model name or path'
    )
    parser.add_argument(
        '--load_in_8bit',
        action='store_true',
        default=True,
        help='Load model in 8-bit quantization (recommended for single GPU)'
    )
    parser.add_argument(
        '--no_8bit',
        action='store_false',
        dest='load_in_8bit',
        help='Disable 8-bit quantization'
    )
    
    # Processing arguments
    parser.add_argument(
        '--batch_size',
        type=int,
        default=128,
        help='Number of images to process in one batch'
    )
    parser.add_argument(
        '--max_batches',
        type=int,
        default=None,
        help='Maximum number of batches to process (for debugging). None = process all'
    )
    parser.add_argument(
        '--max_num_tiles',
        type=int,
        default=12,
        help='Maximum number of image tiles for dynamic preprocessing. Lower values use less memory (try 6 or 4 for OOM issues)'
    )
    parser.add_argument(
        '--max_new_tokens',
        type=int,
        default=512,
        help='Maximum number of tokens to generate in description'
    )
    
    # GPU arguments
    parser.add_argument(
        '--gpu_id',
        type=str,
        default='0',
        help='GPU ID to use (e.g., "0" or "0,1" for multiple GPUs)'
    )
    
    # Prompt arguments
    parser.add_argument(
        '--prompt',
        type=str,
        default='<image>\nDescribe this image in detail. Focus on the main subject, its appearance, colors, and any distinctive features.',
        help='Prompt to use for image description'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.0,
        help='Sampling temperature (0.0 = deterministic)'
    )
    parser.add_argument(
        '--do_sample',
        action='store_true',
        default=False,
        help='Enable sampling (use with temperature > 0)'
    )
    
    return parser.parse_args()

def main():
    # Parse command line arguments
    args = parse_args()
    
    # Set GPU visibility
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    
    # Set memory management env variables to help with fragmentation
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    print("="*80)
    print("Configuration:")
    print(f"  Input directory: {args.input_dir}")
    print(f"  Output file: {args.output_file}")
    print(f"  Model: {args.model_name}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Max batches: {args.max_batches if args.max_batches else 'All'}")
    print(f"  8-bit quantization: {args.load_in_8bit}")
    print(f"  GPU ID: {args.gpu_id}")
    print(f"  Max new tokens: {args.max_new_tokens}")
    print(f"  Temperature: {args.temperature}")
    print("="*80 + "\n")
    
    # Check GPU availability and memory
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
        print(f"GPU: {gpu_name}")
        print(f"Total GPU Memory: {gpu_memory:.2f} GB")
        print()
        
        # Print environment info for debugging
        print("Environment Information:")
        print(f"  PyTorch version: {torch.__version__}")
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  cuDNN version: {torch.backends.cudnn.version()}")
        print(f"  BFloat16 supported: {torch.cuda.is_bf16_supported()}")
        try:
            import transformers
            print(f"  Transformers version: {transformers.__version__}")
        except:
            pass
        try:
            import bitsandbytes
            print(f"  BitsAndBytes version: {bitsandbytes.__version__}")
        except:
            print(f"  BitsAndBytes: Not installed")
        print()
    
    print(f"Loading model...")
    
    # Load model
    model = AutoModel.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        load_in_8bit=args.load_in_8bit,
        low_cpu_mem_usage=True,
        use_flash_attn=True,
        trust_remote_code=True,
        device_map='auto'
    ).eval()
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True, use_fast=False)
    print(f"Model loaded successfully!")
    
    # Get all image paths
    print(f"\nScanning directory: {args.input_dir}")
    image_paths = get_all_image_paths(args.input_dir)
    print(f"Found {len(image_paths)} images")
    
    # Process images in batches
    print(f"\nProcessing images in batches of {args.batch_size}...")
    
    def process_with_args(image_paths, model, tokenizer):
        """Process images in batches with custom arguments."""
        results = {}
        generation_config = dict(
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
        )
        # Only add temperature if do_sample is True
        if args.do_sample:
            generation_config['temperature'] = args.temperature
        
        # Limit number of batches if specified
        total_batches = len(range(0, len(image_paths), args.batch_size))
        if args.max_batches is not None:
            total_batches = min(args.max_batches, total_batches)
            print(f"DEBUG MODE: Processing only first {args.max_batches} batches (out of {len(range(0, len(image_paths), args.batch_size))} total)")
        
        # Process in batches
        batch_count = 0
        for i in tqdm(range(0, len(image_paths), args.batch_size), desc="Processing batches"):
            if args.max_batches is not None and batch_count >= args.max_batches:
                break
            batch_count += 1
            batch_paths = image_paths[i:i + args.batch_size]
            
            # Clear CUDA cache before processing each batch
            if batch_count % 10 == 0:  # Every 10 batches
                torch.cuda.empty_cache()
            
            # Load all images in the batch
            pixel_values_list = []
            num_patches_list = []
            valid_paths = []
            
            for img_path in batch_paths:
                try:
                    pixel_values = load_image(str(img_path), max_num=args.max_num_tiles).to(torch.bfloat16).cuda()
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
            questions = [args.prompt] * len(num_patches_list)
            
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
                        sample_num = filename.split('sample')[-1]
                        sample_key = f"sample_{int(sample_num)}"
                    else:
                        sample_key = filename
                    
                    # Initialize class dict if not exists
                    if class_name not in results:
                        results[class_name] = {}
                    
                    results[class_name][sample_key] = description
                    
            except Exception as e:
                print(f"\nError in batch processing: {e}")
                print(f"Batch size: {len(valid_paths)}, Total patches: {sum(num_patches_list)}")
                
                # Clear cache and retry with individual processing
                torch.cuda.empty_cache()
                
                print("Falling back to individual image processing...")
                # Fall back to individual processing
                for img_path, pixel_values in zip(valid_paths, pixel_values_list):
                    try:
                        response = model.chat(tokenizer, pixel_values, args.prompt, generation_config)
                        
                        # Store result organized by class name
                        class_name = img_path.parent.name
                        filename = img_path.stem
                        if 'sample' in filename:
                            sample_num = filename.split('sample')[-1]
                            sample_key = f"sample_{int(sample_num)}"
                        else:
                            sample_key = filename
                        
                        if class_name not in results:
                            results[class_name] = {}
                        
                        results[class_name][sample_key] = response
                        
                        # Clear cache after each image in fallback mode
                        torch.cuda.empty_cache()
                    except Exception as e2:
                        print(f"Error processing {img_path}: {e2}")
                        class_name = img_path.parent.name
                        filename = img_path.stem
                        if 'sample' in filename:
                            sample_num = filename.split('sample')[-1]
                            sample_key = f"sample_{int(sample_num)}"
                        else:
                            sample_key = filename
                        
                        if class_name not in results:
                            results[class_name] = {}
                        
                        results[class_name][sample_key] = f"ERROR: {str(e2)}"
        
        return results
    
    results = process_with_args(image_paths, model, tokenizer)
    
    # Save results to JSON
    print(f"\nSaving results to {args.output_file}...")
    
    # Create output directory if it doesn't exist
    output_dir = Path(args.output_file).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Count total images processed
    total_images = sum(len(samples) for samples in results.values())
    print(f"Done! Processed {total_images} images across {len(results)} classes.")
    print(f"Results saved to: {args.output_file}")
    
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
