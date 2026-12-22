#!/bin/bash
# Scores many raw files on a Slurm cluster, one array task per file: cuts it and runs the same 2_score.py as on a laptop.
# Nothing in this file has to be edited; account and partition are given when submitting, from the scoring folder:
#
#   sbatch --account=ACCOUNT --partition=PARTITION --array=1-$(wc -l < list.csv) cluster/score_array.sh list.csv OUT MODELS
#
# list.csv: one line per raw file, "name,path", e.g. IEB00811_d1_left,/data/raw/file.mp4 (no header).
# Activate the environment before submitting. On another scheduler, replace SLURM_ARRAY_TASK_ID by its task number.
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
set -eu
LIST=$1 OUT=$2 MODELS=$3
export QT_QPA_PLATFORM=offscreen    # compute nodes have no screen
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
# DeepLabCut writes the model's place into its config.yaml, so every task needs its own copy of the models.
cp -r "$MODELS" "$TMP/models"

IFS=, read -r NAME RAW <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST" | tr -d '\r')"
python scripts/1_cut.py "$RAW" "$NAME" "$TMP/cuts"
python scripts/2_score.py "$TMP"/cuts/*.mp4 --out "$OUT" --models "$TMP/models"
