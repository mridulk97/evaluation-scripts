#!/bin/bash
#SBATCH --account=PAS2099
#SBATCH --job-name=BioAdapter_eval_tol_1m_caption
#SBATCH --time=04:00:00
#SBATCH --cluster=ascend
#SBATCH --partition=nextgen
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --output=/users/PAS2099/justinhylee135/Research/BioAdapter/eval/jobs/output/BioAdapter_eval_tol_1m_caption_%j.out
#SBATCH --error=/users/PAS2099/justinhylee135/Research/BioAdapter/eval/jobs/output/BioAdapter_eval_tol_1m_caption_%j.err

# Load CUDA and activate the environment
module --ignore_cache load cuda/12.4.1
source ~/.bashrc
conda activate BioAdapter

echo "Starting BioAdapter evaluation on TOL 1M caption dataset..."

# # Caption Similarity
# # TaxaAdapter
# cd /users/PAS2099/justinhylee135/Research/BioAdapter
# python eval/caption_sim.py \
#     --reference /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/REAL_tol-1m_subset_1_captions.json \
#     --generated /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/GENERATED_TaxaAdapter_tol-1m_subset_1_captions.json \
#     --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/metrics/ToL-1m/subset1/BioAdapter_results.json \
#     --skip-fid 

# # Flux
# cd /users/PAS2099/justinhylee135/Research/BioAdapter
# python eval/caption_sim.py \
#     --reference /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/REAL_tol-1m_subset_1_captions.json \
#     --generated /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/BASELINE_Flux-dev1-tol-1m_subset_1_captions.json \
#     --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/metrics/ToL-1m/subset1/Flux_Dev1_results.json \
#     --skip-fid 

# # SD3.5
# cd /users/PAS2099/justinhylee135/Research/BioAdapter
# python eval/caption_sim.py \
#     --reference /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/REAL_tol-1m_subset_1_captions.json \
#     --generated /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/BASELINE_sd3.5_tol-1m_subset_1_captions.json \
#     --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/metrics/ToL-1m/subset1/SD3.5_results.json \
#     --skip-fid 

# # SD1.5
# cd /users/PAS2099/justinhylee135/Research/BioAdapter
# python eval/caption_sim.py \
#     --reference /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/REAL_tol-1m_subset_1_captions.json \
#     --generated /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/BASELINE_sd1.5_tol-1m_subset_1_captions.json \
#     --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/metrics/ToL-1m/subset1/SD1.5_results.json \
#     --skip-fid 

# Summarize
## Real
# cd /users/PAS2099/justinhylee135/Research/BioAdapter
# python eval/summarize_captions.py \
#   --input /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/REAL_tol-1m_subset_1_captions.json \
#   --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/Real_summary.json \
#   --model-name meta-llama/Meta-Llama-3-8B-Instruct \
#   --max-captions 50

## TaxaAdapter
cd /users/PAS2099/justinhylee135/Research/BioAdapter
python eval/summarize_captions.py \
  --input /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/GENERATED_TaxaAdapter_tol-1m_subset_1_captions.json \
  --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/TaxaAdapter_summary.json \
  --model-name meta-llama/Meta-Llama-3-8B-Instruct \
  --max-captions 50

## Flux
cd /users/PAS2099/justinhylee135/Research/BioAdapter
python eval/summarize_captions.py \
  --input /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/BASELINE_Flux-dev1-tol-1m_subset_1_captions.json \
  --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/Flux_Dev1_summary.json \
  --model-name meta-llama/Meta-Llama-3-8B-Instruct \
  --max-captions 50

## SD3.5
cd /users/PAS2099/justinhylee135/Research/BioAdapter
python eval/summarize_captions.py \
  --input /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/BASELINE_sd3.5_tol-1m_subset_1_captions.json \
  --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/SD3.5_summary.json \
  --model-name meta-llama/Meta-Llama-3-8B-Instruct \
  --max-captions 50

## SD1.5
cd /users/PAS2099/justinhylee135/Research/BioAdapter
python eval/summarize_captions.py \
  --input /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/ToL-1m/subset1/BASELINE_sd1.5_tol-1m_subset_1_captions.json \
  --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/SD1.5_summary.json \
  --model-name meta-llama/Meta-Llama-3-8B-Instruct \
  --max-captions 50

# Caption Similarity with Summaries
## TaxaAdapter
cd /users/PAS2099/justinhylee135/Research/BioAdapter
python eval/caption_sim.py \
    --reference /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/Real_summary.json \
    --generated /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/TaxaAdapter_summary.json \
    --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/caption_similarity/BioAdapter_results.json \
    --skip-fid 

## Flux
cd /users/PAS2099/justinhylee135/Research/BioAdapter
python eval/caption_sim.py \
    --reference /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/Real_summary.json \
    --generated /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/Flux_Dev1_summary.json \
    --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/caption_similarity/Flux_Dev1_results.json \
    --skip-fid 

## SD3.5
cd /users/PAS2099/justinhylee135/Research/BioAdapter
python eval/caption_sim.py \
    --reference /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/Real_summary.json \
    --generated /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/SD3.5_summary.json \
    --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/caption_similarity/SD3.5_results.json \
    --skip-fid 

## SD1.5
cd /users/PAS2099/justinhylee135/Research/BioAdapter
python eval/caption_sim.py \
    --reference /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/Real_summary.json \
    --generated /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/SD1.5_summary.json \
    --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_summary/ToL-1m/subset1/caption_similarity/SD1.5_results.json \
    --skip-fid 


echo "Finished BioAdapter evaluation on TOL 1M caption dataset."
