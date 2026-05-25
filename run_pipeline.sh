#!/bin/bash

# Configuration
BLENDER_EXECUTABLE="/Applications/Blender.app/Contents/MacOS/Blender"
SCRIPT_PATH="blender_pipeline.py"

# Defaults
SOURCE="original.obj"
TEXTURE="original_texture.png"
RATIO=0.1
OUT_DIR="test_out_blender"
TEX_SIZE=1024

# Ensure Blender exists
if [ ! -f "$BLENDER_EXECUTABLE" ]; then
    echo "Blender not found at $BLENDER_EXECUTABLE. Please update script if installed elsewhere."
    exit 1
fi

echo "Running Blender Pipeline..."
echo "Source: $SOURCE"
echo "Texture: $TEXTURE"
echo "Target Decimation Ratio: $RATIO"
echo "Output Directory: $OUT_DIR"

"$BLENDER_EXECUTABLE" --background -P "$SCRIPT_PATH" -- \
    --source "$SOURCE" \
    --texture "$TEXTURE" \
    --ratio "$RATIO" \
    --out_dir "$OUT_DIR" \
    --tex_size "$TEX_SIZE"

echo "Pipeline Finished! Check $OUT_DIR directory."
