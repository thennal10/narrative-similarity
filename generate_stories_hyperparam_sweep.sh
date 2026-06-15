#!/bin/bash
GPU=4

# Define your hyperparameter ranges
TEMPS=(0.2 0.4 0.6 0.8 1.0)
TOP_PS=(0.85 0.90 0.95 1.0)

# Define only the OLMO models you want to sweep
MODELS=(
    "None:false"
    "allenai/Olmo-3-7B-Instruct-SFT:true:local"
    "allenai/Olmo-3-7B-Instruct-DPO:true:local"
    "allenai/Olmo-3-7B-Instruct:true:local"

)

for TEMP in "${TEMPS[@]}"; do
    for TP in "${TOP_PS[@]}"; do
        OUT_DIR="stories/sweeps/olmo_full_sweep/temp${TEMP}_tp${TP}"
        for entry in "${MODELS[@]}"; do
            
            # Parse the model entry
            IFS=":" read -r MODEL IS_CHAT BACKEND <<< "$entry"
            BACKEND=${BACKEND:-local}
            
            # Clean model name for folder naming (removes slashes)
            SAFE_MODEL_NAME=$(echo "$MODEL" | sed 's/\//_/g')
            
            echo "======================================"
            echo "RUNNING: $MODEL"
            echo "PARAMS: Temp=$TEMP, Top_P=$TP"
            echo "======================================"
            
            # Construct flags
            FLAGS="--temperature $TEMP --top-p $TP --output-dir $OUT_DIR"
            [[ "$IS_CHAT" == "true" ]] && FLAGS="$FLAGS --is_chat"
            [[ "$BACKEND" == "openrouter" ]] && FLAGS="$FLAGS --backend openrouter"

            # Execute
            CUDA_VISIBLE_DEVICES=$GPU python generate_stories.py "$MODEL" $FLAGS
            
        done
    done
done