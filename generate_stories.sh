#!/bin/bash

GPU=0
# Define models: "model_name:is_chat:backend"
MODELS=(
    #"None:false"
    #"allenai/Olmo-3-7B-Instruct-SFT:true"
    #"allenai/Olmo-3-7B-Instruct-DPO:true"
    #"allenai/Olmo-3-7B-Instruct:true"
    #"allenai/Olmo-3-1025-7B:false"
    #"Qwen/Qwen3-30B-A3B:true"
    #"allenai/Olmo-3.1-32B-Instruct:true"
    #"google/gemma-3-27b-it:true"
    "anthropic/claude-opus-4.6:true:openrouter"
    "moonshotai/kimi-k2.5:true:openrouter"
    "google/gemini-3.1-pro-preview:true:openrouter"
    "openai/gpt-5.2:true:openrouter"
)

for entry in "${MODELS[@]}"; do
    IFS=":" read -r MODEL IS_CHAT BACKEND <<< "$entry"
    BACKEND=${BACKEND:-local}
    
    echo "--------------------------------------"
    echo "Processing: $MODEL"
    
    # Construct flags
    FLAGS=""
    [[ "$IS_CHAT" == "true" ]] && FLAGS="--is_chat"
    [[ "$BACKEND" == "openrouter" ]] && FLAGS="$FLAGS --backend openrouter"

    # Execute with CUDA environment variable
    CUDA_VISIBLE_DEVICES=$GPU python generate_stories.py "$MODEL" $FLAGS
done