#!/bin/bash

# Comprehensive Evaluation Script for Text-to-Image Models
# Runs FID, BioCLIP Score, and Classifier Accuracy

set -e  # Exit on error

# Default values
INPUT_DIR="/scratch/bio_diffusion/ip-adapter_runs/samples/ablations/different_prompts_inat_200/taxa_prompt_2/"
REAL_DIR="/scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/inat-200-subset"
OUTPUT_DIR="evaluation_results"
BATCH_SIZE=128
TOP_K=1

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --input_dir|-i)
            INPUT_DIR="$2"
            shift 2
            ;;
        --real_dir|-r)
            REAL_DIR="$2"
            shift 2
            ;;
        --output_dir|-o)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --batch_size|-b)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --top_k|-k)
            TOP_K="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --input_dir, -i    Directory with generated images (required)"
            echo "  --real_dir, -r     Directory with real images (for FID, optional)"
            echo "  --output_dir, -o   Output directory (default: evaluation_results)"
            echo "  --batch_size, -b   Batch size for GPU processing (default: 32)"
            echo "  --top_k, -k        Top-k accuracy (default: 1)"
            echo "  --help, -h         Show this help message"
            echo ""
            echo "Example:"
            echo "  $0 -i generated/ -r real_images/ -o results/ -b 64"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Check required arguments
if [ -z "$INPUT_DIR" ]; then
    echo "Error: --input_dir is required"
    echo "Use --help for usage information"
    exit 1
fi

if [ ! -d "$INPUT_DIR" ]; then
    echo "Error: Input directory does not exist: $INPUT_DIR"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "========================================"
echo "Text-to-Image Model Evaluation Pipeline"
echo "========================================"
echo "Input Directory: $INPUT_DIR"
echo "Output Directory: $OUTPUT_DIR"
echo "Batch Size: $BATCH_SIZE"
echo "========================================"
echo ""

# Get script directory (where evaluation scripts are located)
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# 1. FID Score (if real directory provided)
if [ -n "$REAL_DIR" ]; then
    if [ -d "$REAL_DIR" ]; then
        echo "[1/3] Computing FID Score..."
        python "$SCRIPT_DIR/fid/calculate_fid.py" \
            --generated "$INPUT_DIR" \
            --real "$REAL_DIR" \
            | tee "$OUTPUT_DIR/fid_score.txt"
        echo "✓ FID score saved to: $OUTPUT_DIR/fid_score.txt"
        echo ""
    else
        echo "Warning: Real directory not found: $REAL_DIR"
        echo "Skipping FID computation."
        echo ""
    fi
else
    echo "[1/3] Skipping FID Score (no real directory provided)"
    echo ""
fi

# 2. BioCLIP Score
echo "[2/3] Computing BioCLIP Scores..."
python "$SCRIPT_DIR/bioclip2_inat.py" \
    --input_dir "$INPUT_DIR" \
    --output_file "$OUTPUT_DIR/bioclip_scores.csv" \
    --batch_size "$BATCH_SIZE" \
    | tee "$OUTPUT_DIR/bioclip_summary.txt"
echo "✓ BioCLIP scores saved to: $OUTPUT_DIR/bioclip_scores.csv"
echo ""

# 3. Classifier Accuracy
echo "[3/3] Computing Classifier Accuracy..."
python "$SCRIPT_DIR/classifier_accuracy.py" \
    --input_dir "$INPUT_DIR" \
    --output_dir "$OUTPUT_DIR/accuracy" \
    --batch_size "$BATCH_SIZE" \
    --top_k "$TOP_K" \
    | tee "$OUTPUT_DIR/accuracy_summary.txt"
echo "✓ Classifier accuracy saved to: $OUTPUT_DIR/accuracy/"
echo ""

# Create summary report
echo "========================================"
echo "Evaluation Complete!"
echo "========================================"
echo "Results saved in: $OUTPUT_DIR/"
echo ""
echo "Files created:"
if [ -f "$OUTPUT_DIR/fid_score.txt" ]; then
    echo "  - fid_score.txt (FID score)"
fi
echo "  - bioclip_scores.csv (per-image BioCLIP scores)"
echo "  - bioclip_summary.txt (BioCLIP summary)"
echo "  - accuracy_summary.txt (accuracy summary)"
echo "  - accuracy/classifier_accuracy_summary.json"
echo "  - accuracy/classifier_accuracy_detailed.csv"
echo "  - accuracy/classifier_accuracy_per_class.csv"
echo ""

# Extract key metrics and create a summary
echo "Creating combined summary..."
{
    echo "========================================"
    echo "EVALUATION SUMMARY"
    echo "========================================"
    echo "Input Directory: $INPUT_DIR"
    echo "Evaluation Date: $(date)"
    echo ""
    
    # FID
    if [ -f "$OUTPUT_DIR/fid_score.txt" ]; then
        echo "--- FID Score ---"
        grep -E "FID|FIDInfinity" "$OUTPUT_DIR/fid_score.txt" || echo "FID: See fid_score.txt"
        echo ""
    fi
    
    # BioCLIP
    echo "--- BioCLIP Score ---"
    grep -A 3 "RESULTS SUMMARY" "$OUTPUT_DIR/bioclip_summary.txt" | tail -n 3 || echo "See bioclip_summary.txt"
    echo ""
    
    # Classifier Accuracy
    echo "--- Classifier Accuracy ---"
    grep -A 4 "CLASSIFIER ACCURACY RESULTS" "$OUTPUT_DIR/accuracy_summary.txt" | tail -n 4 || echo "See accuracy_summary.txt"
    echo ""
    
    echo "========================================"
    echo "For detailed results, see files in:"
    echo "$OUTPUT_DIR/"
    echo "========================================"
} > "$OUTPUT_DIR/EVALUATION_SUMMARY.txt"

cat "$OUTPUT_DIR/EVALUATION_SUMMARY.txt"
echo ""
echo "✓ Summary saved to: $OUTPUT_DIR/EVALUATION_SUMMARY.txt"
echo ""
echo "Done! 🎉"
