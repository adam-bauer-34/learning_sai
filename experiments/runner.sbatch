#!/bin/bash

#SBATCH --job-name=ssp245-logeo-ar1
#SBATCH --output=logs/ssp245-logeo-ar1_%A_%a.out
#SBATCH --error=logs/ssp245-logeo-ar1_%A_%a.err

#SBATCH --account=pi-bbcael
#SBATCH --partition=caslake

# --- ARRAY CONFIGURATION ---
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
# ---------------------------

#SBATCH --mail-user=rcc.ambauer@uchicago.edu
# BEGIN,END applies to the array as a whole, not per task: one email when the
# first task starts and one when the last task finishes, rather than one pair
# per array element. add ARRAY_TASKS to the list to get email for every task.
#SBATCH --mail-type=BEGIN,END

# Ensure logs directory exists
cd /project/bbcael/ambauer/learning_sai
mkdir -p logs

# --------------------------------
# Argument parsing (with defaults)
# --------------------------------
MODEL="pco2geowc"
SCENARIO="ssp245"
NOISE_MODEL="AR1"
TMIN=2025
WINDOWING="original"
ECS=3.0
DEG_P_DEC=0.1
N_YRS_RAMP=50
N_ENS=500
TIME="4:00:00"
REG_NOISE=false
SAI_RAMP="linear"
# strong-constraint model only (pco2geosc_reg_noic); empty = model default
SC_NOISE=""
SC_COVAR=""
SC_OBS_PERT=""
# ScenarioMIP7 scenarios only (*-ext); empty = default (median)
CONC_STAT=""
# year SAI begins; empty = --tmin
SAI_START_TIME=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)        MODEL="$2";        shift 2 ;;
        --scenario)     SCENARIO="$2";     shift 2 ;;
        --noise_model)  NOISE_MODEL="$2";  shift 2 ;;
        --tmin)         TMIN="$2";         shift 2 ;;
        --windowing)    WINDOWING="$2";    shift 2 ;;
        --ecs)          ECS="$2";          shift 2 ;;
        --deg_p_dec)    DEG_P_DEC="$2";    shift 2 ;;
        --n_yrs_ramp)   N_YRS_RAMP="$2";   shift 2 ;;
        --n_ens)        N_ENS="$2";        shift 2 ;;
        --time)         TIME="$2";         shift 2 ;;
        --reg_noise)    REG_NOISE=true;    shift ;;
        --sai_ramp)     SAI_RAMP="$2";     shift 2 ;;
        --sc_noise)     SC_NOISE="$2";     shift 2 ;;
        --sc_covar)     SC_COVAR="$2";     shift 2 ;;
        --sc_obs_pert)  SC_OBS_PERT="$2";  shift 2 ;;
        --conc_stat)    CONC_STAT="$2";    shift 2 ;;
        --sai_start_time) SAI_START_TIME="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# 1. Define the parameter array
PARAMS=(5 10 15 20 25 30)
CURRENT_PARAM=${PARAMS[$SLURM_ARRAY_TASK_ID]}

# --------------------------------
# Metadata header
# --------------------------------

echo "======================================"
echo " Job name        : $SLURM_JOB_NAME"
echo " Master job ID   : $SLURM_ARRAY_JOB_ID"
echo " Array task ID   : $SLURM_ARRAY_TASK_ID"
echo " Parameter value : $CURRENT_PARAM"
echo " Node list       : $SLURM_JOB_NODELIST"
echo " Cores allocated : $SLURM_CPUS_PER_TASK"
echo " Time limit      : $TIME"
echo " Memory (MB)     : $SLURM_MEM_PER_NODE"
echo " Start time      : $(date)"
echo "--------------------------------------"
echo " model           : $MODEL"
echo " scenario        : $SCENARIO"
echo " noise_model     : $NOISE_MODEL"
echo " tmin            : $TMIN"
echo " windowing       : $WINDOWING"
echo " ecs             : $ECS"
echo " deg_p_dec       : $DEG_P_DEC"
echo " n_yrs_ramp      : $N_YRS_RAMP"
echo " n_ens           : $N_ENS"
echo " reg_noise       : $REG_NOISE"
echo " sai_ramp        : $SAI_RAMP"
[[ -n "$SC_NOISE$SC_COVAR$SC_OBS_PERT" ]] && echo " sc (noise/covar/pert): ${SC_NOISE:-dflt} / ${SC_COVAR:-dflt} / ${SC_OBS_PERT:-dflt}"
[[ -n "$CONC_STAT" ]] && echo " conc_stat       : $CONC_STAT"
[[ -n "$SAI_START_TIME" ]] && echo " sai_start_time  : $SAI_START_TIME"
echo "======================================"
echo ""

# Load environment
module load python/miniforge-25.3.0
source activate /project/bbcael/ambauer/envs/var_assim_sai

# Prevent libraries from spawning their own threads
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "Starting Array Task $SLURM_ARRAY_TASK_ID with Param $CURRENT_PARAM"

# Build optional flags, then pass to var-assim
OPTIONAL_FLAGS=""                                            
[[ "$REG_NOISE" == true ]] && OPTIONAL_FLAGS="--reg_noise" 
[[ -n "$SC_NOISE" ]]    && OPTIONAL_FLAGS+=" --sc_noise $SC_NOISE"
[[ -n "$SC_COVAR" ]]    && OPTIONAL_FLAGS+=" --sc_covar $SC_COVAR"
[[ -n "$SC_OBS_PERT" ]] && OPTIONAL_FLAGS+=" --sc_obs_pert $SC_OBS_PERT"
[[ -n "$CONC_STAT" ]]   && OPTIONAL_FLAGS+=" --conc_stat $CONC_STAT"
[[ -n "$SAI_START_TIME" ]] && OPTIONAL_FLAGS+=" --sai_start_time $SAI_START_TIME"

var-assim \
    --model        "$MODEL"       \
    --scenario     "$SCENARIO"    \
    --noise_model  "$NOISE_MODEL" \
    \
    --tmin         "$TMIN"        \
    --windowing    "$WINDOWING"   \
    \
    --theta        "$CURRENT_PARAM" \
    --ecs          "$ECS"         \
    \
    --deg_p_dec    "$DEG_P_DEC"   \
    --n_yrs_ramp   "$N_YRS_RAMP"  \
    --sai_ramp     "$SAI_RAMP"    \
    \
    --n_ens        "$N_ENS"       \
    --save_output                 \
    $OPTIONAL_FLAGS               

EXIT_CODE=$?

echo ""
echo "--------------------------------------"
echo " End time  : $(date)"
echo " Exit code : $EXIT_CODE"
echo "--------------------------------------"

exit $EXIT_CODE