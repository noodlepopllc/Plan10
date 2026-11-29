#!/bin/bash
set -euo pipefail

config -R
source .env

mkdir -p $2/output
output="$2/output"

basepath="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

GLOBAL_REGISTRY="$2/global_registry.json"

TMP_THINKING="$THINKING"
THINKING="False"

#scene_out=$2/scene$3
scene_out=$2/scene
mkdir -p $scene_out

if [[ ! -f "$output/story.txt" ]]; then
    python $basepath/builders/storywriter.py -S $1 -O $output/story.txt
fi


if [[ ! -f "$output/script.txt" || ! -f "$output/world.txt" ]]; then
    # python $basepath/builders/script.py $1 $output
    script $1 $output --story $output/story.txt --registry $GLOBAL_REGISTRY
fi



# if [[ ! -f "$output/complete.json" ]]; then
#    python $basepath/builders/scriptwriter.py $1 $output
# fi

# python $basepath/renderer/renderer.py $2 $3 > $2/scene.txt

# echo "✅ Pipeline complete: scene $2"

render_identity $GLOBAL_REGISTRY $2/assets.txt

LLM_BACKUP=$LLM_BACKEND
LLM_BACKEND="transformers"

bot "$2/assets.txt" -F --max-steps 3
create_metadata --context $2/assets/context.json --registry $GLOBAL_REGISTRY --script $output/script.txt --output $output/final_script.txt --format header

LLM_BACKEND=$LLM_BACKUP
THINKING=$TMP_THINKING

create_shots $output/final_script.txt $scene_out --bypass-director



echo "✅ Pipeline complete: scene $2"
