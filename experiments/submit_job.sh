#!/bin/bash
# submit.sh — wrapper around script.sbatch

# --------------------------------
# Defaults (must match script.sbatch)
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

# --------------------------------
# Parse arguments
# --------------------------------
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

# --------------------------------
# Resource allocation (model-dependent)
# --------------------------------
CPUS_PER_TASK=16   # default, matches runner.sbatch fallback
MEM="80G"          # default, matches runner.sbatch fallback

if [[ "$MODEL" == "pco2geowc3_reg" ]]; then
    CPUS_PER_TASK=40
    MEM="100G"
fi

# --------------------------------
# Build optional flags string
# --------------------------------
OPTIONAL_FLAGS=""                                         
[[ "$REG_NOISE" == true ]] && OPTIONAL_FLAGS="--reg_noise"
[[ -n "$SC_NOISE" ]]    && OPTIONAL_FLAGS+=" --sc_noise $SC_NOISE"
[[ -n "$SC_COVAR" ]]    && OPTIONAL_FLAGS+=" --sc_covar $SC_COVAR"
[[ -n "$SC_OBS_PERT" ]] && OPTIONAL_FLAGS+=" --sc_obs_pert $SC_OBS_PERT"
[[ -n "$CONC_STAT" ]]   && OPTIONAL_FLAGS+=" --conc_stat $CONC_STAT"
[[ -n "$SAI_START_TIME" ]] && OPTIONAL_FLAGS+=" --sai_start_time $SAI_START_TIME"

# --------------------------------
# Build job name from all params
# --------------------------------
JOB_NAME="${SCENARIO}-${MODEL}-${NOISE_MODEL}-${WINDOWING}-ecs${ECS}-dpdec${DEG_P_DEC}-ens${N_ENS}-ramp${SAI_RAMP}"
# strong-constraint variants would otherwise share a job name (and log files)
if [[ -n "$SC_NOISE$SC_COVAR$SC_OBS_PERT" ]]; then
    JOB_NAME+="-sc${SC_NOISE:-dflt}-${SC_COVAR:-dflt}-${SC_OBS_PERT:-dflt}"
fi
[[ -n "$CONC_STAT" ]] && JOB_NAME+="-co2${CONC_STAT}"
[[ -n "$SAI_START_TIME" ]] && JOB_NAME+="-sai${SAI_START_TIME}"
mkdir -p logs

# --------------------------------
# Submit
# --------------------------------
echo "Submitting job: $JOB_NAME (cpus-per-task=$CPUS_PER_TASK, mem=$MEM)"

sbatch \
    --time="$TIME" \
    --cpus-per-task="$CPUS_PER_TASK" \
    --mem="$MEM" \
    --job-name="$JOB_NAME" \
    --output="logs/${JOB_NAME}_%A_%a.out" \
    --error="logs/${JOB_NAME}_%A_%a.err" \
    experiments/runner.sbatch \
        --model        "$MODEL"       \
        --scenario     "$SCENARIO"    \
        --noise_model  "$NOISE_MODEL" \
        --tmin         "$TMIN"        \
        --windowing    "$WINDOWING"   \
        --ecs          "$ECS"         \
        --deg_p_dec    "$DEG_P_DEC"   \
        --n_yrs_ramp   "$N_YRS_RAMP"  \
        --sai_ramp     "$SAI_RAMP"    \
        --n_ens        "$N_ENS"       \
        --time         "$TIME"        \
        $OPTIONAL_FLAGS