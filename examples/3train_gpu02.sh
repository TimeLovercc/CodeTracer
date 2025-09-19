
export WANDB_API_KEY=02573d84f32efa1d737f82c0e2ef86e6aeaa9924
export PYTHONPATH=$PYTHONPATH:$(pwd):$(pwd)/src
export E2B_API_KEY=e2b_e4b98fede8037ba905fbbc57c4cf3a5c24e67d30
export HF_ALLOW_CODE_EVAL=1

CUDA_VISIBLE_DEVICES=5 ACCELERATE_LOG_LEVEL=info \
    accelerate launch --config_file src/configs/accelerate_configs/ddp.yaml \
    --num_processes=1 \
    --main_process_port 29513 \
    scripts/run_train.py --config src/configs/config_demo_code.yaml \
    --use_vllm False \
    --num_generations 8 \
    --output_dir outputs/prm-add-10240 \
    --overwrite_output_dir false \
    --save_steps 1 \
    --watermark_context_width 2 \
    --reward_funcs per_token_watermark code \
    --reward_weights 10.0 1.0 \
    --prm true 
    # --code_ckpt_path outputs/sft-humaneval/checkpoints/best/
    # --dataset_name humaneval \
    # --dataset_prompt_column prompt \