"""Evaluate a fine-tuned DINOv2 classifier on Tree-of-Life style JSON datasets.

This script loads:
  * a DINOv2 checkpoint produced by train_dino_tol.py
  * the accompanying species_to_idx.json mapping
  * a JSON file listing image records (e.g., tol1m_subset_1.json)

It then measures top-1/top-5 accuracy over the specified images.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from tqdm import tqdm
import timm

class SpeciesFolderDataset(Dataset):
    """Dataset that loads generated samples organized by species folders.

    Expected structure:
        sample_dir/
            Animalia_Chordata_Aves_.../
                Animalia_Chordata_Aves_..._sample_001.png
    Folder names should match the taxonomic_name string (spaces or underscores).
    """

    def __init__(
        self,
        sample_dir: Path,
        species_to_idx: Dict[str, int],
        transform=None,
    ):
        self.sample_dir = Path(sample_dir)
        self.transform = transform
        self.samples: List[Tuple[Path, int, str]] = []

        if not self.sample_dir.exists():
            raise FileNotFoundError(f"Sample directory does not exist: {self.sample_dir}")

        skipped_species = 0
        species_seen = set()

        for folder in sorted(self.sample_dir.iterdir()):
            if not folder.is_dir():
                continue

            folder_name = folder.name
            candidates = [
                folder_name,
                folder_name.replace("_", " "),
            ]
            species = None
            for cand in candidates:
                if cand in species_to_idx:
                    species = cand
                    break

            if species is None:
                skipped_species += 1
                print(f"⚠️ Skipping folder '{folder_name}' (not found in species mapping)")
                continue

            label = species_to_idx[species]
            species_seen.add(species)

            image_paths = sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.jpeg"))
            if not image_paths:
                continue

            for img_path in image_paths:
                self.samples.append((img_path, label, species))

        if skipped_species:
            print(f"⚠️ Skipped {skipped_species} folders with unknown species names")

        print(f"Loaded {len(self.samples)} images spanning {len(species_seen)} species")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, species = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, species


def load_species_mapping(mapping_path: Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    with open(mapping_path, "r") as fp:
        data = json.load(fp)

    mapping = data.get("species_to_idx", data)
    if not isinstance(mapping, dict):
        raise ValueError(f"Unrecognized mapping format in {mapping_path}")

    species_to_idx = {species: int(idx) for species, idx in mapping.items()}
    idx_to_species = {idx: species for species, idx in species_to_idx.items()}
    print(f"Loaded {len(species_to_idx)} species indices from {mapping_path}")
    return species_to_idx, idx_to_species


class DINOv2Classifier(nn.Module):
    """Wrapper: timm DINOv2/DINOv3 backbone + LayerNorm + linear classification head.
    
    Compatible with both DINOv2 and DINOv3 models from timm.
    Supports loading checkpoints from both old (classifier.0/classifier.1) 
    and new (norm/head) naming conventions.
    """
    
    def __init__(
        self,
        model_name: str = 'vit_base_patch16_dinov3.lvd1689m',
        pretrained: bool = True,
        num_classes: int = 1000,
        img_size: int = 256,
    ):
        super().__init__()
        
        # Load timm DINOv2/DINOv3 model
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove head, return features
            img_size=img_size,
        )
        
        # Get embedding dimension
        self.embed_dim = self.backbone.num_features
        
        # Classification head with LayerNorm (using Sequential for compatibility)
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, num_classes)
        )
        
        # Also create references for new naming (for easier access)
        self.norm = self.classifier[0]
        self.head = self.classifier[1]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract features (class token)
        features = self.backbone(x)
        # Apply normalization and classification
        logits = self.classifier(features)
        return logits


def get_transforms(model_name: str, img_size: int):
    """Get evaluation transforms using timm's data config."""
    data_config = timm.data.resolve_data_config({}, model=model_name)
    
    if img_size:
        data_config['input_size'] = (3, img_size, img_size)
    
    transform = timm.data.create_transform(
        input_size=data_config['input_size'],
        is_training=False,
        mean=data_config['mean'],
        std=data_config['std'],
        interpolation=data_config['interpolation'],
    )
    
    return transform


def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)):
    """Compute top-k accuracy."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.item())
        return res


def evaluate(model, loader, device):
    """Evaluate model and compute overall + per-species accuracy."""
    model.eval()
    
    total_correct_top1 = 0
    total_correct_top5 = 0
    total_samples = 0
    
    per_species_correct = defaultdict(int)
    per_species_total = defaultdict(int)
    
    all_predictions = []
    all_labels = []
    all_species = []
    
    with torch.no_grad():
        for images, labels, species_batch in tqdm(loader, desc="Evaluating"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            logits = model(images)
            
            # Compute accuracy
            batch_size = labels.size(0)
            correct_top1, correct_top5 = accuracy(logits, labels, topk=(1, 5))
            
            total_correct_top1 += correct_top1
            total_correct_top5 += correct_top5
            total_samples += batch_size
            
            # Track per-species accuracy
            _, pred = logits.topk(1, 1, True, True)
            pred = pred.squeeze(1)
            
            for i in range(batch_size):
                species = species_batch[i]
                per_species_total[species] += 1
                if pred[i] == labels[i]:
                    per_species_correct[species] += 1
            
            # Store for confusion matrix if needed
            all_predictions.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_species.extend(species_batch)
    
    # Compute overall accuracy
    acc_top1 = 100.0 * total_correct_top1 / total_samples
    acc_top5 = 100.0 * total_correct_top5 / total_samples
    
    return {
        'top1': acc_top1,
        'top5': acc_top5,
        'total_samples': total_samples,
        'per_species_correct': per_species_correct,
        'per_species_total': per_species_total,
        'predictions': all_predictions,
        'labels': all_labels,
        'species': all_species,
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate a ToL DINOv2 classifier on generated samples')
    
    # Model / checkpoint
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help='Path to trained DINO checkpoint (e.g., checkpoint_latest.pth)')
    parser.add_argument('--species-idx', type=Path, required=True,
                        help='Path to species_to_idx.json generated during training')
    parser.add_argument('--model_name', type=str, default='vit_base_patch14_dinov2.lvd142m',
                        help='timm model name (default: vit_base_patch14_dinov2.lvd142m)')
    parser.add_argument('--img_size', type=int, default=None,
                        help='Input image size. Defaults to checkpoint value or 224.')
    
    # Data
    parser.add_argument('--sample-dir', type=Path, required=True,
                        help='Directory containing generated images organized by species folders')
    
    # Evaluation
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    
    # Output
    parser.add_argument('--output_json', type=Path, default=None,
                        help='Optional path to save detailed metrics JSON')
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint first to auto-detect model config
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    species_to_idx, idx_to_species = load_species_mapping(args.species_idx)
    
    # Extract model config from checkpoint args
    ckpt_args = checkpoint.get('args', {})
    
    # Auto-detect or use provided model name
    model_name = args.model_name or ckpt_args.get('model') or ckpt_args.get('model_name') or ckpt_args.get('arch') or 'vit_base_patch14_dinov2.lvd142m'
    print(f"Using model: {model_name}")
    
    if args.img_size:
        img_size = args.img_size
        print(f"Using provided image size: {img_size}")
    else:
        # Try to get from checkpoint args
        img_size = ckpt_args.get('img_size')
        if img_size:
            print(f"Auto-detected image size from checkpoint: {img_size}")
        else:
            # Fallback based on model name
            if 'dinov3' in model_name:
                img_size = 256
                print(f"No img_size in checkpoint. Using default for DINOv3: {img_size}")
            else:
                img_size = 224
                print(f"No img_size in checkpoint. Using default for DINOv2: {img_size}")
    
    print(f"\nCheckpoint info:")
    print(f"  - Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"  - Model: {model_name}")
    print(f"  - Image size: {img_size}")
    if 'best_acc' in checkpoint:
        print(f"  - Best validation accuracy: {checkpoint['best_acc']:.2f}%")
    
    num_classes = len(species_to_idx)
    
    # Get num_classes from checkpoint if available, otherwise use mapping
    num_classes_ckpt = ckpt_args.get('num_classes', None)
    
    if num_classes_ckpt and num_classes_ckpt != num_classes:
        print(f"\nWARNING: Checkpoint was trained with {num_classes_ckpt} classes, "
              f"but mapping has {num_classes} classes!")
        print(f"Using {num_classes_ckpt} from checkpoint for model architecture.")
        num_classes = num_classes_ckpt
    
    # Create model with detected/specified architecture
    print(f"\nCreating model...")
    model = DINOv2Classifier(
        model_name=model_name,
        pretrained=False,  # We'll load trained weights
        num_classes=num_classes,
        img_size=img_size,
    )
    
    # Load weights - handle different checkpoint formats
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        raise ValueError("Checkpoint format not recognized. Expected 'state_dict' or 'model_state_dict' key.")
    
    # Load with strict=False to handle naming differences
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    
    # Check if loading was successful (classifier weights should be present)
    if missing_keys:
        # Filter out the reference keys (norm/head) which are just aliases
        critical_missing = [k for k in missing_keys if not (k.startswith('norm.') or k.startswith('head.'))]
        if critical_missing:
            print(f"WARNING: Missing keys in checkpoint: {critical_missing}")
    
    model = model.to(device)
    model.eval()
    
    # Create transform using the detected/specified model name and img_size
    transform = get_transforms(model_name, img_size)
    
    # Create dataset
    print(f"\nLoading evaluation set from {args.sample_dir}")
    dataset = SpeciesFolderDataset(
        sample_dir=args.sample_dir,
        species_to_idx=species_to_idx,
        transform=transform,
    )
    
    if len(dataset) == 0:
        print("ERROR: No images found! Check sample_dir and train_json paths.")
        return
    
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    
    # Evaluate
    print(f"\nEvaluating on {len(dataset)} images...")
    results = evaluate(model, loader, device)
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Total samples: {results['total_samples']}")
    print(f"Top-1 Accuracy: {results['top1']:.2f}%")
    print(f"Top-5 Accuracy: {results['top5']:.2f}%")
    print(f"Species evaluated: {len(results['per_species_total'])}")
    
    # Per-category accuracy
    print("\n" + "-"*60)
    print("PER-SPECIES ACCURACY (Top 10 best and worst)")
    print("-"*60)
    
    # Compute per-category accuracy percentages
    per_species_acc = {}
    for species in results['per_species_total']:
        correct = results['per_species_correct'][species]
        total = results['per_species_total'][species]
        per_species_acc[species] = 100.0 * correct / total if total > 0 else 0.0
    
    # Sort by accuracy
    sorted_species = sorted(per_species_acc.items(), key=lambda x: x[1], reverse=True)
    
    # print("\nBest performing species:")
    # for species, acc in sorted_species[:10]:
    #     total = results['per_species_total'][species]
    #     print(f"  {species[:60]:60s} | {acc:6.2f}% | {total:4d} samples")
    
    # print("\nWorst performing species:")
    # for species, acc in sorted_species[-10:]:
    #     total = results['per_species_total'][species]
    #     print(f"  {species[:60]:60s} | {acc:6.2f}% | {total:4d} samples")
    
    # Save detailed results if requested
    if args.output_json:
        output_data = {
            'overall': {
                'top1_accuracy': results['top1'],
                'top5_accuracy': results['top5'],
                'total_samples': results['total_samples'],
                'num_species': len(results['per_species_total']),
            },
            'per_species': {
                species: {
                    'accuracy': per_species_acc[species],
                    'correct': results['per_species_correct'][species],
                    'total': results['per_species_total'][species],
                }
                for species in results['per_species_total']
            },
            'args': {
                'checkpoint': str(args.checkpoint),
                'species_idx': str(args.species_idx),
                'sample_dir': str(args.sample_dir),
                'batch_size': args.batch_size,
                'num_workers': args.num_workers,
                'model_name': model_name,
                'img_size': img_size,
            },
            'checkpoint_info': {
                'path': str(args.checkpoint),
                'epoch': checkpoint.get('epoch', None),
                'best_acc': checkpoint.get('best_acc', None),
                'model_name': model_name,
                'img_size': img_size,
                'num_classes': num_classes,
            }
        }
        
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nDetailed results saved to: {args.output_json}")
    
    print("\n" + "="*60)


if __name__ == '__main__':
    main()
