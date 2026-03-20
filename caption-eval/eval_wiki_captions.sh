#!/bin/bash
#SBATCH --account=PAS2099
#SBATCH --job-name=BioAdapter_eval_wiki_caption
#SBATCH --time=02:00:00
#SBATCH --cluster=ascend
#SBATCH --partition=nextgen
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --output=/users/PAS2099/justinhylee135/Research/BioAdapter/eval/jobs/output/BioAdapter_eval_wiki_caption_%j.out
#SBATCH --error=/users/PAS2099/justinhylee135/Research/BioAdapter/eval/jobs/output/BioAdapter_eval_wiki_caption_%j.err

# Load CUDA and activate the environment
module --ignore_cache load cuda/12.4.1
source ~/.bashrc
conda activate BioAdapter

echo "Starting BioAdapter evaluation on Wiki caption dataset..."

# Summarize
## tol-1m
cd /users/PAS2099/justinhylee135/Research/BioAdapter
python eval/summarize_captions.py \
  --input /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/Wiki/REAL_tol-1m_subset_1_captions.json \
  --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/Wiki/REAL_tol-1m_subset_1_summary.json \
  --model-name meta-llama/Meta-Llama-3-8B-Instruct \
  --max-captions 50

# Caption Similarity with Summaries
## inat
cd /users/PAS2099/justinhylee135/Research/BioAdapter
python eval/caption_sim.py \
    --reference /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/Wiki/REAL_inat_summary.json \
    --generated /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/Wiki/WIKI_inat_captions.json \
    --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/metrics/Wiki/WIKI_inat_results.json \
    --skip-fid 

## tol-1m
cd /users/PAS2099/justinhylee135/Research/BioAdapter
python eval/caption_sim.py \
    --reference /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/Wiki/REAL_tol-1m_subset_1_captions.json \
    --generated /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/captions/Wiki/REAL_tol-1m_subset_1_summary.json \
    --output /fs/scratch/PAS2099/lee.10369/BioAdapter/eval_results/caption_sim/metrics/Wiki/WIKI_tol-1m_results.json \
    --skip-fid 

echo "Finished BioAdapter evaluation on Wiki caption dataset."
