#!/bin/bash

# Common settings
MODEL="infly/OpenCoder-1.5B-Instruct"
TASK="humaneval"
WM="coderl"
SEED=42
DELTA=2.0
CONTEXT_WIDTH=2
SWITCH_THRESHOLD="0.5"
ENTROPY_THRESHOLD=1.2
LIMIT="20"

# Define checkpoints and GPUs for each run
CHECKPOINTS=(
    "outputs/orm-masked-adv-clamp/checkpoint-90/"
    "outputs/orm-masked-adv-clamp/checkpoint-100/"
    "outputs/orm-masked-adv-clamp/checkpoint-110/"
    "outputs/orm-masked-adv-clamp/checkpoint-113/"
)

GPUS=("7" "7" "7" "4")

# Function to run evaluation
run_eval() {
    local checkpoint=$1
    local gpu=$2
    local run_id=$3
    
    echo "Starting run ${run_id} with checkpoint ${checkpoint} on GPU ${gpu}"
    
    # Set environment variables
    export CUDA_VISIBLE_DEVICES=${gpu}
    export WANDB_API_KEY=02573d84f32efa1d737f82c0e2ef86e6aeaa9924
    export PYTHONPATH=$PYTHONPATH:$(pwd)
    export PYTHONPATH=$PYTHONPATH:$(pwd)/src
    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export RAYON_NUM_THREADS=1
    export HF_ALLOW_CODE_EVAL=1
    export CPATH="$CONDA_PREFIX/include:$CPATH"
    export LIBRARY_PATH="$CONDA_PREFIX/lib:$LIBRARY_PATH"
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
    
    # Run evaluation
    python scripts/run_eval.py \
        --model ${MODEL} \
        --task_name ${TASK} \
        --output_dir ./outputs/eval_run_${run_id} \
        --batch_size 20 \
        --max_length 2048 \
        --precision "bf16" \
        --temperature 0.2 \
        --top_p 0.95 \
        --n_samples 20 \
        --wm ${WM} \
        --gamma 0.5 \
        --delta ${DELTA} \
        --postprocess true \
        --allow_code_execution true \
        --detection_z_threshold 4.0 \
        --context_width ${CONTEXT_WIDTH} \
        --switch_threshold ${SWITCH_THRESHOLD} \
        --entropy_threshold ${ENTROPY_THRESHOLD} \
        --seed ${SEED} \
        --code_model ${checkpoint} \
        --limit ${LIMIT}
}

# Launch all evaluations in parallel
for i in {0..3}; do
    run_eval "${CHECKPOINTS[$i]}" "${GPUS[$i]}" "$((i+1))" &
done

# Wait for all background processes to finish
wait

echo "All evaluation runs completed!"