#!/bin/bash
set -euo pipefail

config -R
source .env

basepath="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

echo "$basepath"

# Define the global registry path (lives in your project root $2)
GLOBAL_REGISTRY="$2/global_registry.json"

TMP_THINKING="$THINKING"
THINKING="False"

if [[ ! -d "$2/story" ]]; then
    mkdir -p $2/story
    story --seed $1 --output $2/story
fi


scene_out=$2/scene$3
mkdir -p $scene_out

output="$scene_out/output"
mkdir -p $output

# Only run if the script for this scene hasn't been generated yet
if [[ ! -f "$output/script.txt" ]]; then
    echo "🎬 Processing Scene $3..."
    
    # Pass the --registry flag explicitly.
    # Scene 1: File doesn't exist -> Python creates it in INITIAL MODE.
    # Scene 2+: File exists -> Python merges into it in INCREMENTAL MODE.
    script $1 $output --story $2/story/scene$3.story --registry $GLOBAL_REGISTRY
    
    echo "✅ Scene $3 complete. Registry updated at $GLOBAL_REGISTRY"
fi

render_identity $GLOBAL_REGISTRY $2/assets.txt


LLM_BACKUP=$LLM_BACKEND
LLM_BACKEND="transformers"
bot "$2/assets.txt" -F --max-steps 3
LLM_BACKEND=$LLM_BACKUP

THINKING=$TMP_THINKING

create_metadata --context $2/assets/context.json --registry $GLOBAL_REGISTRY --script $output/script.txt --output $output/final_script.txt --format header
create_shots $output/final_script.txt $scene_out $2/story/cold_open$3.txt

echo "✅ Pipeline complete: scene $2"

