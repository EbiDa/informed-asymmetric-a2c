#!/bin/bash
#SBATCH --job-name informed-asymmetric-a2c
#SBATCH --nodes=1 # Number of computing nodes.
#SBATCH --time=900 # Max. runtime in minutes.
#SBATCH --partition=normal
#SBATCH --mem=96000 # Reserved RAM for the job in MB.
#SBATCH --output logs/log-%j.txt # Standard output goes to this file.
#SBATCH --error logs/log-%j.txt # Standard error goes to this file.
#SBATCH --cpus-per-task=72 # Number of CPU cores.
#SBATCH --gres=gpu:0 # GPU setting.


# ACTIVATE ANACONDA
source ~/.bashrc
conda activate aac-310

# Start xvfb
Xvfb :1 -screen 0 1024x768x24 -ac +extension GLX +render -noreset &> xvfb.log &
export DISPLAY=':1'

# RUN BENCHMARK
python run_residual_informativeness.py
# python run_prediction_gain_informativeness.py