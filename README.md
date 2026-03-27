# Evaluation Scripts for Text-to-Image Models

A comprehensive suite of evaluation tools for text-to-image diffusion models, with focus on biological organism generation.

## 📊 Available Metrics

### 1. **BioCLIP Score** - Text-Image Alignment
Measures how well generated images match their text prompts using BioCLIP embeddings.

**Script**: `bioclip2_inat.py` (optimized with GPU batch processing)

```bash
python bioclip2_inat.py --input_dir /path/to/images --batch_size 64
```

- **Range**: 0-100 (higher is better)
- **Good score**: >60
- **What it measures**: Semantic similarity between text and image

### 2. **Classifier Accuracy** - Classification Correctness ⭐ NEW!
Tests whether generated images can be correctly classified into their intended categories.

**Script**: `classifier_accuracy.py`

```bash
python classifier_accuracy.py --input_dir /path/to/images --output_dir results/
```

- **Range**: 0-100% (higher is better)
- **Good score**: >80%
- **What it measures**: Fine-grained classification correctness

### 3. **FID Score** - Overall Quality
Measures distribution similarity between generated and real images.

**Script**: `fid/fid_score.py`

```bash
python fid/fid_score.py --path1 generated/ --path2 real_images/
```

- **Range**: 0-∞ (lower is better)
- **Good score**: <50
- **What it measures**: Overall quality and diversity

---

## 🚀 Quick Start

### Run All Evaluations at Once

```bash
./run_all_evaluations.sh \
    --input_dir /path/to/generated/images \
    --real_dir /path/to/real/images \
    --output_dir results/ \
    --batch_size 64
```

This will compute FID, BioCLIP scores, and Classifier Accuracy in one go!

---

## 📖 Documentation

- **[CLASSIFIER_ACCURACY_README.md](CLASSIFIER_ACCURACY_README.md)** - Complete guide to classifier accuracy
- **[METRICS_COMPARISON.md](METRICS_COMPARISON.md)** - When to use which metric
- **[CLASSIFIER_ACCURACY_EXAMPLES.md](CLASSIFIER_ACCURACY_EXAMPLES.md)** - Real-world examples and interpretation
- **[OPTIMIZATION_NOTES.md](OPTIMIZATION_NOTES.md)** - GPU optimization details

---

## 📁 Directory Structure

```
evaluation-scripts/
├── bioclip2_inat.py              # BioCLIP score (GPU optimized)
├── bioclip_level_wise.py         # BioCLIP for hierarchical evaluation
├── classifier_accuracy.py         # NEW! Classification accuracy
├── lpips.py                       # Perceptual similarity
├── run_all_evaluations.sh        # Run all metrics
├── fid/                           # FID score implementation
├── metrics/                       # Additional metrics
└── docs/                          # Documentation
    ├── CLASSIFIER_ACCURACY_README.md
    ├── METRICS_COMPARISON.md
    ├── CLASSIFIER_ACCURACY_EXAMPLES.md
    └── OPTIMIZATION_NOTES.md
```


## 💻 Requirements

```bash
pip install open_clip torch torchvision pillow pandas tqdm numpy scipy
```

For GPU acceleration (highly recommended):
- CUDA-compatible GPU
- PyTorch with CUDA support

---