#!/bin/bash -l
#SBATCH --job-name=ds677_install
#SBATCH --output=%x.%j.out
#SBATCH --partition=course
#SBATCH --account=2026-fall-ds-677-ikoutis-no239
#SBATCH --qos=course
#SBATCH --time=01:00:00
#SBATCH --ntasks=4
#SBATCH --mem=16G

module load Miniforge3
conda config --set solver libmamba 2>/dev/null || true
conda env create -f ds677.yml -p /course/2026/fall/ds/677/ikoutis/no239/envs/ds677
