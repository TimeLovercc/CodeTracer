#!/bin/bash

# Common settings
MODEL="infly/OpenCoder-1.5B-Instruct"
TASK="humaneval"
WM="coderl"
SEED=42
DELTA=2.0
CONTEXT_WIDTH=2
LIMIT="20"
ENTROPY_THRESHOLD=1.2

# Define checkpoint and different switch thresholds
CHECKPOINT="outputs/orm-masked-adv-clamp/checkpoint-113/"
GPUS=("2" "2" "5" "5")
SWITCH_THRESHOLDS=("0.6" "0.7" "0.8" "0.9")

# Function to run evaluation
run_eval() {
    local switch_threshold=$1
    local gpu=$2
    local run_id=$3
    
    echo "Starting run ${run_id} with checkpoint ${CHECKPOINT} on GPU ${gpu} using switch threshold ${switch_threshold}"
    
    # Set environment variables
    export CUDA_VISIBLE_DEVICES=${gpu}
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
        --output_dir ./outputs/eval_threshold_${switch_threshold} \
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
        --switch_threshold ${switch_threshold} \
        --entropy_threshold ${ENTROPY_THRESHOLD} \
        --seed ${SEED} \
        --code_model ${CHECKPOINT} 
        # --limit ${LIMIT}
}

# Launch all evaluations in parallel
for i in {0..3}; do
    run_eval "${SWITCH_THRESHOLDS[$i]}" "${GPUS[$i]}" "$((i+1))" &
done

# Wait for all background processes to finish
wait

echo "All evaluation runs completed!"