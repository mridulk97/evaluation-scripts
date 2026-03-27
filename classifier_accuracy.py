"""
Classifier Accuracy Evaluation for Text-to-Image Models

This script evaluates how well generated images can be correctly classified
into their intended categories using a pre-trained classifier.

For biological organisms, we use BioCLIP as the classifier.
"""

import open_clip
from PIL import Image
import torch
import os
import glob
from tqdm import tqdm
import argparse
import json
import pandas as pd
from collections import defaultdict


class ClassifierAccuracyEvaluator:
    def __init__(self, model_name='hf-hub:imageomics/bioclip-2', device=None):
        """
        Initialize the classifier for accuracy evaluation.
        
        Args:
            model_name: Name of the CLIP model to use
            device: Device to run on (cuda/cpu)
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        print(f"Loading classifier model: {model_name}...")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        
        self.model = self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully!")
    
    def load_class_names_from_directory(self, directory):
        """
        Load class names from directory structure.
        Expected structure: directory/class_name/image1.jpg, image2.jpg, ...
        
        Returns:
            List of class names (folder names)
        """
        class_names = []
        for folder_name in sorted(os.listdir(directory)):
            folder_path = os.path.join(directory, folder_name)
            if os.path.isdir(folder_path):
                class_names.append(folder_name)
        return class_names
    
    def load_images_by_class(self, directory, max_images_per_class=None):
        """
        Load images organized by class from directory structure.
        
        Args:
            directory: Root directory containing class subfolders
            max_images_per_class: Optional limit on images per class
            
        Returns:
            Dictionary mapping class_name -> list of (image, image_path)
        """
        images_by_class = {}
        
        print(f"Loading images from: {directory}")
        for folder_name in tqdm(os.listdir(directory)):
            folder_path = os.path.join(directory, folder_name)
            
            if os.path.isdir(folder_path):
                images_by_class[folder_name] = []
                
                image_paths = glob.glob(os.path.join(folder_path, "*"))
                image_paths = [p for p in image_paths if p.lower().endswith(
                    ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.gif'))]
                
                if max_images_per_class:
                    image_paths = image_paths[:max_images_per_class]
                
                for img_path in image_paths:
                    try:
                        image = Image.open(img_path).convert('RGB')
                        images_by_class[folder_name].append((image, img_path))
                    except Exception as e:
                        print(f"Error loading image {img_path}: {e}")
        
        return images_by_class
    
    def classify_batch(self, images, candidate_classes, batch_size=32):
        """
        Classify a batch of images into one of the candidate classes.
        
        Args:
            images: List of PIL images
            candidate_classes: List of class names to classify into
            batch_size: Batch size for processing
            
        Returns:
            List of predicted class indices
        """
        # Encode text labels once
        text_tokens = self.tokenizer(candidate_classes).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        
        predictions = []
        
        # Process images in batches
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            
            # Preprocess and stack images
            image_tensors = torch.stack([
                self.preprocess(img) for img in batch_images
            ]).to(self.device)
            
            with torch.no_grad():
                image_features = self.model.encode_image(image_tensors)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                
                # Calculate similarity to all classes
                similarity = image_features @ text_features.T  # (batch_size, num_classes)
                
                # Get predicted class for each image
                batch_predictions = similarity.argmax(dim=-1).cpu().tolist()
                predictions.extend(batch_predictions)
        
        return predictions
    
    def format_class_name(self, class_name):
        """
        Convert folder name to human-readable class name.
        E.g., "00001_Animalia_Chordata_Aves_Passeriformes_Turdidae_Turdus_migratorius"
        -> "Turdus migratorius" (genus + species)
        """
        parts = class_name.split('_')
        
        # If it follows the pattern: number_kingdom_phylum_class_order_family_genus_species
        if len(parts) >= 8:
            genus = parts[-2]
            species = parts[-1]
            return f"{genus} {species}"
        
        # Otherwise, just clean up underscores
        return ' '.join(parts[1:]) if parts[0].isdigit() else ' '.join(parts)
    
    def evaluate_accuracy(self, images_by_class, batch_size=32, 
                         use_formatted_names=True, top_k=1):
        """
        Evaluate classifier accuracy on generated images.
        
        Args:
            images_by_class: Dict mapping class_name -> list of (image, path)
            batch_size: Batch size for processing
            use_formatted_names: Whether to format class names for classification
            top_k: Consider top-k predictions (top-1 for strict accuracy)
            
        Returns:
            Dictionary with accuracy metrics and detailed results
        """
        # Prepare class names for classification
        original_classes = sorted(images_by_class.keys())
        
        if use_formatted_names:
            candidate_classes = [self.format_class_name(c) for c in original_classes]
        else:
            candidate_classes = original_classes
        
        print(f"\nEvaluating on {len(original_classes)} classes...")
        print(f"Using {'formatted' if use_formatted_names else 'original'} class names")
        print(f"Evaluating top-{top_k} accuracy")
        
        # Store detailed results
        detailed_results = []
        per_class_accuracy = {}
        
        total_correct = 0
        total_images = 0
        
        # Evaluate each class
        for true_idx, true_class in enumerate(tqdm(original_classes)):
            images_data = images_by_class[true_class]
            images = [img for img, _ in images_data]
            image_paths = [path for _, path in images_data]
            
            if not images:
                continue
            
            # Get predictions
            if top_k == 1:
                predictions = self.classify_batch(images, candidate_classes, batch_size)
                correct = sum(1 for pred in predictions if pred == true_idx)
            else:
                # For top-k, we need similarity scores
                predictions = self.classify_batch_topk(images, candidate_classes, 
                                                      batch_size, k=top_k)
                correct = sum(1 for pred_list in predictions if true_idx in pred_list)
            
            class_accuracy = correct / len(images) if len(images) > 0 else 0
            per_class_accuracy[true_class] = {
                'accuracy': class_accuracy,
                'correct': correct,
                'total': len(images),
                'formatted_name': candidate_classes[true_idx]
            }
            
            total_correct += correct
            total_images += len(images)
            
            # Store detailed results
            if top_k == 1:
                for img_path, pred_idx in zip(image_paths, predictions):
                    detailed_results.append({
                        'image_path': img_path,
                        'true_class': true_class,
                        'true_class_formatted': candidate_classes[true_idx],
                        'predicted_class': original_classes[pred_idx],
                        'predicted_class_formatted': candidate_classes[pred_idx],
                        'correct': pred_idx == true_idx
                    })
        
        overall_accuracy = total_correct / total_images if total_images > 0 else 0
        
        results = {
            'overall_accuracy': overall_accuracy,
            'total_correct': total_correct,
            'total_images': total_images,
            'num_classes': len(original_classes),
            'per_class_accuracy': per_class_accuracy,
            'detailed_results': detailed_results,
            'top_k': top_k
        }
        
        return results
    
    def classify_batch_topk(self, images, candidate_classes, batch_size=32, k=5):
        """
        Classify images and return top-k predictions.
        
        Returns:
            List of lists, where each inner list contains k predicted class indices
        """
        # Encode text labels once
        text_tokens = self.tokenizer(candidate_classes).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        
        predictions = []
        
        # Process images in batches
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            
            image_tensors = torch.stack([
                self.preprocess(img) for img in batch_images
            ]).to(self.device)
            
            with torch.no_grad():
                image_features = self.model.encode_image(image_tensors)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                
                similarity = image_features @ text_features.T
                
                # Get top-k predictions
                topk_indices = similarity.topk(k, dim=-1).indices.cpu().tolist()
                predictions.extend(topk_indices)
        
        return predictions


def print_results(results):
    """Print evaluation results in a formatted way."""
    print('\n' + '='*70)
    print('CLASSIFIER ACCURACY RESULTS')
    print('='*70)
    print(f"Overall Accuracy: {results['overall_accuracy']*100:.2f}%")
    print(f"Correct Classifications: {results['total_correct']} / {results['total_images']}")
    print(f"Number of Classes: {results['num_classes']}")
    print(f"Top-{results['top_k']} Accuracy")
    print('='*70)
    
    # Print per-class statistics
    per_class = results['per_class_accuracy']
    
    print("\nPer-Class Accuracy (Top 10 and Bottom 10):")
    print("-" * 70)
    
    # Sort by accuracy
    sorted_classes = sorted(per_class.items(), 
                           key=lambda x: x[1]['accuracy'], 
                           reverse=True)
    
    print("\nBest Performing Classes:")
    for class_name, stats in sorted_classes[:10]:
        print(f"  {stats['formatted_name'][:40]:40s} | "
              f"{stats['accuracy']*100:5.1f}% ({stats['correct']}/{stats['total']})")
    
    print("\nWorst Performing Classes:")
    for class_name, stats in sorted_classes[-10:]:
        print(f"  {stats['formatted_name'][:40]:40s} | "
              f"{stats['accuracy']*100:5.1f}% ({stats['correct']}/{stats['total']})")
    
    print('='*70)


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate classifier accuracy for generated images'
    )
    parser.add_argument('--input_dir', '-i', type=str, required=True,
                       help='Directory with class subfolders containing generated images')
    parser.add_argument('--output_dir', '-o', type=str, default=None,
                       help='Directory to save results (JSON and CSV)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for processing (default: 32)')
    parser.add_argument('--model', type=str, default='hf-hub:imageomics/bioclip-2',
                       help='Classifier model to use (default: bioclip-2)')
    parser.add_argument('--max_images_per_class', type=int, default=None,
                       help='Maximum images to evaluate per class')
    parser.add_argument('--top_k', type=int, default=1,
                       help='Evaluate top-k accuracy (default: 1 for strict accuracy)')
    parser.add_argument('--use_raw_names', action='store_true',
                       help='Use raw folder names instead of formatted class names')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = ClassifierAccuracyEvaluator(model_name=args.model)
    
    # Load images
    images_by_class = evaluator.load_images_by_class(
        args.input_dir, 
        max_images_per_class=args.max_images_per_class
    )
    
    if not images_by_class:
        print("Error: No images found in the input directory!")
        return
    
    # Evaluate accuracy
    results = evaluator.evaluate_accuracy(
        images_by_class,
        batch_size=args.batch_size,
        use_formatted_names=not args.use_raw_names,
        top_k=args.top_k
    )
    
    # Print results
    print_results(results)
    
    # Save results if output directory specified
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Save summary JSON
        summary = {
            'overall_accuracy': results['overall_accuracy'],
            'total_correct': results['total_correct'],
            'total_images': results['total_images'],
            'num_classes': results['num_classes'],
            'top_k': results['top_k'],
            'per_class_accuracy': {
                k: {
                    'accuracy': v['accuracy'],
                    'correct': v['correct'],
                    'total': v['total'],
                    'formatted_name': v['formatted_name']
                }
                for k, v in results['per_class_accuracy'].items()
            }
        }
        
        summary_path = os.path.join(args.output_dir, 'classifier_accuracy_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\nSummary saved to: {summary_path}")
        
        # Save detailed results CSV
        if results['detailed_results']:
            df = pd.DataFrame(results['detailed_results'])
            csv_path = os.path.join(args.output_dir, 'classifier_accuracy_detailed.csv')
            df.to_csv(csv_path, index=False)
            print(f"Detailed results saved to: {csv_path}")
        
        # Save per-class accuracy CSV
        per_class_df = pd.DataFrame([
            {
                'class_name': k,
                'formatted_name': v['formatted_name'],
                'accuracy': v['accuracy'],
                'correct': v['correct'],
                'total': v['total']
            }
            for k, v in results['per_class_accuracy'].items()
        ])
        per_class_path = os.path.join(args.output_dir, 'classifier_accuracy_per_class.csv')
        per_class_df.to_csv(per_class_path, index=False)
        print(f"Per-class accuracy saved to: {per_class_path}")


if __name__ == '__main__':
    main()

# Example usage:
# python evaluation-scripts/classifier_accuracy.py --input_dir /path/to/generated/images --output_dir results/
# python evaluation-scripts/classifier_accuracy.py -i /path/to/images -o results/ --batch_size 64 --top_k 5
