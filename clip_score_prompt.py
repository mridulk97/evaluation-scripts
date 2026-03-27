import open_clip
from PIL import Image
import torch
import os
import glob
import pandas as pd
from tqdm import tqdm
import argparse


def load_images_from_directory(directory):
    """Load all images from a directory (recursively)"""
    images = []
    image_paths = []
    
    # Find all images recursively
    for ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.gif']:
        image_paths.extend(glob.glob(os.path.join(directory, '**', f'*{ext}'), recursive=True))
        image_paths.extend(glob.glob(os.path.join(directory, '**', f'*{ext.upper()}'), recursive=True))
    
    print(f"Found {len(image_paths)} images")
    
    for img_path in tqdm(image_paths, desc="Loading images"):
        try:
            image = Image.open(img_path).convert('RGB')
            images.append(image)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
    
    return images, image_paths


def calculate_clip_scores(images, prompt, model, preprocess_val, tokenizer, device, batch_size=32):
    """Calculate CLIP scores for images with respect to a single prompt"""
    scores = []
    
    # Tokenize the prompt once
    text_tokens = tokenizer([prompt]).to(device)
    
    # Encode text features once
    with torch.no_grad(), torch.cuda.amp.autocast():
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)
    
    # Process images in batches
    for i in tqdm(range(0, len(images), batch_size), desc="Calculating scores"):
        batch_images = images[i:i + batch_size]
        
        # Preprocess images and stack them
        image_tensors = torch.stack([preprocess_val(img) for img in batch_images]).to(device)
        
        # Encode image features
        with torch.no_grad(), torch.cuda.amp.autocast():
            image_features = model.encode_image(image_tensors)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            
            # Compute similarity scores
            batch_scores = (image_features @ text_features.T).squeeze(-1) * 100
            scores.extend(batch_scores.cpu().tolist())
    
    return scores


def main():
    parser = argparse.ArgumentParser(description='Calculate CLIP scores for images with respect to a text prompt')
    parser.add_argument('--input_dir', '-i', type=str, required=True,
                        help='Directory containing images (searched recursively)')
    parser.add_argument('--prompt', '-p', type=str, required=True,
                        help='Text prompt/sentence to compare images against')
    parser.add_argument('--output_file', '-o', type=str, default=None,
                        help='Optional CSV file to save detailed results')
    parser.add_argument('--bioclip_version', '-b', type=str, default='openai-vit-l-14',
                        choices=['bioclip-1', 'bioclip-2', 'biotrove', 'openai-vit-b-32', 'openai-vit-l-14'],
                        help='Version of CLIP model to use (default: openai-vit-b-32)')
    parser.add_argument('--biotrove_checkpoint', type=str, 
                        default='/home/mridul/code_bio_diffusion/evaluation-scripts/bioclip_level/biotroveclip-vit-b-16-from-openai-epoch-40.pt',
                        help='Path to BioTrove checkpoint file (only used when --bioclip_version=biotrove)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for processing images (default: 32)')
    args = parser.parse_args()

    # Set up device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load the model, preprocessors, and tokenizer
    if args.bioclip_version == 'openai-vit-b-32':
        print("Loading OpenAI CLIP ViT-B/32 model...")
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
        tokenizer = open_clip.get_tokenizer('ViT-B-32')
    elif args.bioclip_version == 'openai-vit-l-14':
        print("Loading OpenAI CLIP ViT-L/14 model...")
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai')
        tokenizer = open_clip.get_tokenizer('ViT-L-14')
    elif args.bioclip_version == 'bioclip-2':
        print("Loading BioCLIP-2 model...")
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip-2')
        tokenizer = open_clip.get_tokenizer('hf-hub:imageomics/bioclip-2')
    elif args.bioclip_version == 'bioclip-1':
        print("Loading BioCLIP-1 model...")
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip')
        tokenizer = open_clip.get_tokenizer('hf-hub:imageomics/bioclip')
    elif args.bioclip_version == 'biotrove':
        print("Loading BioTrove CLIP model...")
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai')
        tokenizer = open_clip.get_tokenizer('ViT-B-16')
        
        print(f"Loading BioTrove checkpoint from: {args.biotrove_checkpoint}")
        checkpoint = torch.load(args.biotrove_checkpoint, map_location='cpu', weights_only=False)
        
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        model.load_state_dict(state_dict, strict=False)
        print("BioTrove checkpoint loaded successfully!")
    else:
        raise ValueError(f"Unknown model version: {args.bioclip_version}")
    
    model = model.to(device)
    model.eval()
    print("Model loaded successfully!\n")

    # Load images
    print(f"Loading images from: {args.input_dir}")
    images, image_paths = load_images_from_directory(args.input_dir)
    
    if len(images) == 0:
        print("No images found! Exiting.")
        return
    
    # Calculate CLIP scores
    print(f"\nCalculating CLIP scores for prompt: '{args.prompt}'")
    scores = calculate_clip_scores(images, args.prompt, model, preprocess_val, tokenizer, device, args.batch_size)
    
    # Calculate statistics
    avg_score = sum(scores) / len(scores)
    max_score = max(scores)
    min_score = min(scores)
    
    # Print results
    print('\n' + '='*70)
    print('RESULTS SUMMARY')
    print('='*70)
    print(f'Prompt: "{args.prompt}"')
    print(f'Number of images: {len(images)}')
    print(f'Average CLIP score: {avg_score:.4f}')
    # print(f'Min CLIP score: {min_score:.4f}')
    # print(f'Max CLIP score: {max_score:.4f}')
    print('='*70)
    
    # Save detailed results if output file specified
    if args.output_file:
        results = []
        for img_path, score in zip(image_paths, scores):
            results.append({
                'image_path': img_path,
                'prompt': args.prompt,
                'clip_score': round(score, 4)
            })
        
        df = pd.DataFrame(results)
        df = df.sort_values('clip_score', ascending=False)
        df.to_csv(args.output_file, index=False)
        print(f'\nDetailed results saved to: {args.output_file}')
        print(f'Top 5 images by CLIP score:')
        for idx, row in df.head().iterrows():
            print(f"  {row['clip_score']:.4f} - {os.path.basename(row['image_path'])}")


if __name__ == '__main__':
    main()

# Example usage:
# Standard OpenAI CLIP (recommended for general image evaluation):
# python evaluation-scripts/clip_score_prompt.py --input_dir /path/to/images --prompt "a photo of a bird" --bioclip_version openai-vit-b-32
# 
# BioCLIP (for biological/species evaluation):
# python evaluation-scripts/clip_score_prompt.py --input_dir /path/to/images --prompt "a photo of a bird" --bioclip_version bioclip-1
# 
# With output file:
# python evaluation-scripts/clip_score_prompt.py --input_dir /path/to/images --prompt "a photo of a bird" --output_file results.csv --bioclip_version openai-vit-b-32
