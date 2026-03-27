#!/bin/bash
#SBATCH -J BIOCLIP_calc_rock_bird
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12               # 4 procs × 8 workers
#SBATCH --time=1:00:00
#SBATCH --partition=a100_normal_q
#SBATCH --account=imageomicswithanuj
#SBATCH --qos=tc_a100_normal_short
#SBATCH --output=/scratch/bio_diffusion/slurm_logs_eval/%j-%x.out


export OMP_NUM_THREADS=1
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
export MASTER_PORT=$(( (RANDOM%20000)+30000 ))

module reset
module load Miniconda3/24.7.1-0
source ~/.bashrc
conda activate bio_up
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib/

echo "Starting BioCLIP calculation..."

echo "Lambda = 0.0 ..."

python /home/mridul/code_bio_diffusion/evaluation-scripts/bioclip2_inat.py \
--input_dir /scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/lambda/rock_bird/rock_bird_0 \
--bioclip_version bioclip-1

echo "Lambda = 0.1 ..."

python /home/mridul/code_bio_diffusion/evaluation-scripts/bioclip2_inat.py \
--input_dir /scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/lambda/rock_bird/rock_bird_0.1 \
--bioclip_version bioclip-1

echo "Lambda = 0.2 ..."

python /home/mridul/code_bio_diffusion/evaluation-scripts/bioclip2_inat.py \
--input_dir /scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/lambda/rock_bird/rock_bird_0.2 \
--bioclip_version bioclip-1

echo "Lambda = 0.25 ..."

python /home/mridul/code_bio_diffusion/evaluation-scripts/bioclip2_inat.py \
--input_dir /scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/lambda/rock_bird/rock_bird_0.25 \
--bioclip_version bioclip-1

echo "Lambda = 0.4 ..."

python /home/mridul/code_bio_diffusion/evaluation-scripts/bioclip2_inat.py \
--input_dir /scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/lambda/rock_bird/rock_bird_0.4 \
--bioclip_version bioclip-1

echo "Lambda = 0.5 ..."

python /home/mridul/code_bio_diffusion/evaluation-scripts/bioclip2_inat.py \
--input_dir /scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/lambda/rock_bird/rock_bird_0.5 \
--bioclip_version bioclip-1

echo "Lambda = 0.6 ..."

python /home/mridul/code_bio_diffusion/evaluation-scripts/bioclip2_inat.py \
--input_dir /scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/lambda/rock_bird/rock_bird_0.6 \
--bioclip_version bioclip-1

echo "Lambda = 0.75 ..."

python /home/mridul/code_bio_diffusion/evaluation-scripts/bioclip2_inat.py \
--input_dir /scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/lambda/rock_bird/rock_bird_0.75 \
--bioclip_version bioclip-1

echo "Lambda = 0.8 ..."

python /home/mridul/code_bio_diffusion/evaluation-scripts/bioclip2_inat.py \
--input_dir /scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/lambda/rock_bird/rock_bird_0.8 \
--bioclip_version bioclip-1

echo "Lambda = 1.0 ..."

python /home/mridul/code_bio_diffusion/evaluation-scripts/bioclip2_inat.py \
--input_dir /scratch/bio_diffusion/ip-adapter_runs/samples/REBUTTAL/lambda/rock_bird/rock_bird_1.0 \
--bioclip_version bioclip-1