import open_clip
from PIL import Image
import torch
import json
import os
import glob
import pandas as pd
from tqdm import tqdm
import argparse

import argparse

# Global model variables - will be loaded in main()
model = None
preprocess_train = None
preprocess_val = None
tokenizer = None
device = None


def load_images_from_directories(directory):
    # Dictionary to store images with labels
    images_dict = {}


    # Find all folders in the current directory that match the pattern
    for folder_name in tqdm(os.listdir(directory)):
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


def calculate_clip_score_batch(images, prompts, batch_size=32):
    """
    Calculate CLIP scores for a batch of images and prompts.
    More efficient than processing one at a time.
    """
    scores = []
    
    # Process in batches
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i + batch_size]
        batch_prompts = prompts[i:i + batch_size]
        
        # Preprocess images and stack them
        image_tensors = torch.stack([preprocess_val(img) for img in batch_images]).to(device)
        text_tokens = tokenizer(batch_prompts).to(device)
        
        # Encode image and text features and normalize
        with torch.no_grad(), torch.cuda.amp.autocast():
            image_features = model.encode_image(image_tensors)
            text_features = model.encode_text(text_tokens)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            
            # Compute similarity scores (diagonal for paired samples)
            batch_scores = (image_features * text_features).sum(dim=-1) * 100
            scores.extend(batch_scores.cpu().tolist())
    
    return scores


def main():
    parser = argparse.ArgumentParser(description='Evaluate BioCLIP scores for generated images')
    parser.add_argument('--input_dir', '-i', type=str, required=True,
                        help='Directory containing label subfolders with images')
    parser.add_argument('--output_file', '-o', type=str, default=None,
                        help='Optional CSV file to save detailed results')
    parser.add_argument('--bioclip_version', '-b', type=str, default='bioclip-1',
                        choices=['bioclip-1', 'bioclip-2', 'biotrove', 'clip'],
                        help='Version of CLIP model to use (default: bioclip-1)')
    parser.add_argument('--clip_model', type=str, default='ViT-L-14',
                        help='OpenCLIP model architecture for --bioclip_version=clip (default: ViT-L-14)')
    parser.add_argument('--clip_pretrained', type=str, default='openai',
                        help='Pretrained weights for --bioclip_version=clip (default: openai)')
    parser.add_argument('--biotrove_checkpoint', type=str, 
                        default='/home/mridul/code_bio_diffusion/evaluation-scripts/bioclip_level/biotroveclip-vit-b-16-from-openai-epoch-40.pt',
                        help='Path to BioTrove checkpoint file (only used when --bioclip_version=biotrove)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for processing images (default: 32)')
    args = parser.parse_args()

    # Set up device
    global model, preprocess_train, preprocess_val, tokenizer, device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load the model, preprocessors, and tokenizer
    if args.bioclip_version == 'bioclip-2':
        print("Loading BioCLIP - 2 model...")
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip-2')
        tokenizer = open_clip.get_tokenizer('hf-hub:imageomics/bioclip-2')
    elif args.bioclip_version == 'bioclip-1':
        print("Loading BioCLIP - 1 model...")
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip')
        tokenizer = open_clip.get_tokenizer('hf-hub:imageomics/bioclip')
    elif args.bioclip_version == 'biotrove':
        print("Loading BioTrove CLIP model...")
        # BioTrove uses ViT-B-16 architecture from OpenAI
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai')
        tokenizer = open_clip.get_tokenizer('ViT-B-16')
        
        # Load the BioTrove checkpoint
        print(f"Loading BioTrove checkpoint from: {args.biotrove_checkpoint}")
        checkpoint = torch.load(args.biotrove_checkpoint, map_location='cpu', weights_only=False)
        
        # Handle different checkpoint formats
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        model.load_state_dict(state_dict, strict=False)
        print("BioTrove checkpoint loaded successfully!")
    elif args.bioclip_version == 'clip':
        print(f"Loading standard CLIP model ({args.clip_model}, pretrained={args.clip_pretrained})...")
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            args.clip_model, pretrained=args.clip_pretrained
        )
        tokenizer = open_clip.get_tokenizer(args.clip_model)
    else:
        raise ValueError(f"Unknown model version: {args.bioclip_version}")
    
    # Move model to GPU
    model = model.to(device)
    model.eval()  # Set to evaluation mode
    print("Model loaded successfully!")

    # Load images from directories
    print(f"\nLoading images from: {args.input_dir}")
    images_dict = load_images_from_directories(args.input_dir)

    total_score = 0
    total_number = 0
    results = []

    # Process images in batches for efficiency
    print("\nProcessing images...")
    for label, images in tqdm(images_dict.items()):
        parts = label.split("_")
        # If first part looks like a numeric ID (e.g. "02680"), skip it
        if parts[0].isdigit():
            taxonomy_parts = parts[1:]
        else:
            taxonomy_parts = parts
        
        if args.bioclip_version == 'clip':
            prompt = 'a photo of ' + ' '.join(taxonomy_parts)
        else:
            prompt = ' '.join(taxonomy_parts)
        
        # Create a list of prompts (same prompt for all images in this label)
        prompts = [prompt] * len(images)
        
        # Calculate scores in batches
        scores = calculate_clip_score_batch(images, prompts, batch_size=args.batch_size)
        
        # Accumulate results
        total_number += len(scores)
        total_score += sum(scores)
        
        if args.output_file:
            for score in scores:
                results.append({
                    'label': label,
                    'prompt': prompt,
                    'score': round(score, 4)
                })

    # Print summary
    print('\n' + '='*50)
    print('RESULTS SUMMARY')
    print('='*50)
    print(f'Total score: {total_score}')
    print(f'Total number of images: {total_number}')
    avg_score = total_score / total_number if total_number > 0 else 0
    print(f'Average score: {avg_score:.4f}')
    print(f'Model: {args.bioclip_version}')
    print('='*50)

    # Save detailed results if output file specified
    if args.output_file:
        df = pd.DataFrame(results)
        df.to_csv(args.output_file, index=False)
        print(f'\nDetailed results saved to: {args.output_file}')


if __name__ == '__main__':
    main()

# Example usage:
# BioCLIP-2:
# python evaluation-scripts/bioclip2_inat.py --input_dir /path/to/generated/images --bioclip_version bioclip-2
# 
# BioCLIP-1:
# python evaluation-scripts/bioclip2_inat.py --input_dir /path/to/generated/images --bioclip_version bioclip-1
#
# BioTrove:
# python evaluation-scripts/bioclip2_inat.py --input_dir /path/to/generated/images --bioclip_version biotrove
#
# Standard CLIP (OpenAI ViT-L/14):
# python evaluation-scripts/bioclip2_inat.py --input_dir /path/to/generated/images --bioclip_version clip
#
# Standard CLIP with custom architecture:
# python evaluation-scripts/bioclip2_inat.py --input_dir /path/to/generated/images --bioclip_version clip --clip_model ViT-B-32 --clip_pretrained openai