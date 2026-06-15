#!/bin/bash

GPU=3
OUTPUT_DIR=stories

# Define blocks of models: each entry is a space-separated list.
MODEL_BLOCKS=(
    "allenai/Olmo-3-7B-Instruct-SFT allenai/Olmo-3-7B-Instruct-DPO allenai/Olmo-3-7B-Instruct::olmo_rr"
    "Qwen/Qwen3-30B-A3B allenai/Olmo-3.1-32B-Instruct google/gemma-3-27b-it::open_source_rr"
    "anthropic/claude-opus-4.6 moonshotai/kimi-k2.5 google/gemini-3.1-pro-preview openai/gpt-5.2::closed_source_rr"

)

for block in "${MODEL_BLOCKS[@]}"; do
    echo "--------------------------------------"
    echo "Processing block: $block"

    # Convert the block into positional arguments for the Python script.
    read -r -a MODELS <<< "$block"

    # Support optional explicit output subdir separated by "::"
    if [[ "$block" == *"::"* ]]; then
        block_models=${block%%::*}
        block_out=${block##*::}
    else
        block_models=$block
        block_out=
    fi
    read -r -a MODELS <<< "$block_models"

    if [[ -z "$block_out" ]]; then
        BLOCK_NAME=$(echo "$block_models" | tr ' /' '__' | tr -s '_' )
        OUTDIR="$OUTPUT_DIR/$BLOCK_NAME"
    else
        OUTDIR="$OUTPUT_DIR/$block_out"
    fi

    CUDA_VISIBLE_DEVICES=$GPU python generate_multiple_stories.py \
        --models "${MODELS[@]}" \
        --output-dir "$OUTDIR" \
        --backend openrouter \
        --is_chat \
        --max-new-tokens 242144 # largely just for kimi 

done
