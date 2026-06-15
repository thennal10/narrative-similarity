#!/bin/bash

set -euo pipefail

folder="stories/open_source_models"
output_folder="stories/components/open_source_models"
mkdir -p "$output_folder"

shopt -s nullglob
files=("$folder"/*.jsonl)

if [ ${#files[@]} -eq 0 ]; then
    echo "No .jsonl files found in $folder"
    exit 1
fi

for file in "${files[@]}"; do
    filename=$(basename -- "$file")
    python extract_components.py --story-file "$file" --output-file "$output_folder/$filename" --model gpt-5
done