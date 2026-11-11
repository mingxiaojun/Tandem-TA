#!/usr/bin/env bash
#SBATCH -J tb4_paper_cache
#SBATCH -p intel
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -o logs/slurm-%x-%j.out
#SBATCH -e logs/slurm-%x-%j.err
set -euo pipefail
source "${PROJECT_DIR:-/online1/linxin_group/wangmingming/AI/TandemDA_ThreeBranch_4Fold}/job/_common.sh"
setup_job

ANALYSIS_ROOT="${ANALYSIS_ROOT:-$WORKFLOW_ROOT/paper_analysis_v1}"
METADATA_ROOT="$ANALYSIS_ROOT/metadata"
TERRAIN_NPY="${TERRAIN_NPY:-$PROJECT_DIR/glo30_terrain_indices_common_grid.npy}"
ELEVATION_NPY="${ELEVATION_NPY:-/online1/linxin_group/wangmingming/AI/biasnet_stage2_ddp/glo30_elevation_common_grid.npy}"
GRID_STRIDE="${GRID_STRIDE:-4}"
EXPECTED_TIMES="${EXPECTED_TIMES:-1460}"

require_file "$TERRAIN_NPY"
require_file "$ELEVATION_NPY"
mkdir -p "$METADATA_ROOT"
cp "$PROJECT_DIR/paper_analysis/README.md" "$ANALYSIS_ROOT/README.md"

python "$PROJECT_DIR/paper_analysis/audit_paper_analysis_contract.py" \
  --workflow-root "$WORKFLOW_ROOT" \
  --dataset-root "$DATASET_ROOT" \
  --out-dir "$METADATA_ROOT" \
  --expected-times "$EXPECTED_TIMES" \
  --overwrite

python "$PROJECT_DIR/paper_analysis/build_paper_analysis_cache.py" \
  --workflow-root "$WORKFLOW_ROOT" \
  --dataset-root "$DATASET_ROOT" \
  --terrain-npy "$TERRAIN_NPY" \
  --elevation-npy "$ELEVATION_NPY" \
  --common-manifest "$METADATA_ROOT/common_test_manifest.csv" \
  --out-dir "$ANALYSIS_ROOT" \
  --grid-stride "$GRID_STRIDE" \
  --overwrite

python "$PROJECT_DIR/paper_analysis/validate_paper_analysis_cache.py" \
  --cache-dir "$ANALYSIS_ROOT" \
  --expected-times "$EXPECTED_TIMES"

echo "Paper-analysis cache complete: $ANALYSIS_ROOT"
