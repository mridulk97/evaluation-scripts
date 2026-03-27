#!/bin/bash
# Quick FID calculation with proper class matching

echo "============================================"
echo "FID Calculation ... "
echo "============================================"
echo ""

# GENERATED="/fs/ess/PAS2136/bio_diffusion/ip-adapter_runs/samples/samples/taxabind_2gpus_58k_10samples"
# GENERATED="/scratch/bio_diffusion/ip-adapter_runs/samples/inat_mini/taxadiffusion_inat200_compare_340k"
# GENERATED='/scratch/bio_diffusion/ip-adapter_runs/samples/inat_mini_birds_subset_levels_380k/subset_inat_200_mapped_run2'
# REAL_ALL="/projects/ml4science/DATASETS/iNaturalist/images/train_mini"
# REAL_SUBSET="/projects/ml4science/DATASETS/iNaturalist/images/train_mini_inat_200"

# GENERATED="/scratch/bio_diffusion/ip-adapter_runs/samples/SUPPLEMENTARY/inat_extra/subset_1103_one_per_family"
# REAL_ALL="/projects/ml4science/DATASETS/iNaturalist/images/train_mini"
# REAL_SUBSET="/projects/ml4science/DATASETS/iNaturalist/images/inat_subset_1103_one_per_family_train_mini"

GENERATED="/scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/long_tailed/subset_1_image"
REAL_ALL="/projects/ml4science/DATASETS/iNaturalist/images/train_mini"
REAL_SUBSET="/scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/inat-200-subset"

echo "Step 1: Creating matched subset of real images"
echo "--------------------------------------------"
echo ""

python prepare_subset_fid.py \
  --generated "$GENERATED" \
  --real_all "$REAL_ALL" \
  --output_real "$REAL_SUBSET" \
  --symlink

if [ $? -ne 0 ]; then
    echo "❌ Failed to create subset. Check errors above."
    exit 1
fi

echo ""
echo "Step 2: Calculating FID score"
echo "--------------------------------------------"
echo ""

python calculate_fid.py \
  --real "$REAL_SUBSET" \
  --generated "$GENERATED" \
  --batch-size 128 \
  --num-workers 12

FID_EXIT_CODE=$?

# echo ""
# echo "Step 3: Cleaning up symlink directory"
# echo "--------------------------------------------"

# if [ -d "$REAL_SUBSET" ]; then
#     echo "Removing symlink directory: $REAL_SUBSET"
#     rm -rf "$REAL_SUBSET"
#     echo "✅ Cleanup complete"
# else
#     echo "⚠️  Directory not found (may have been cleaned already)"
# fi

echo ""
if [ $FID_EXIT_CODE -eq 0 ]; then
    echo "✅ Done!"
else
    echo "❌ FID calculation failed (exit code: $FID_EXIT_CODE)"
fi