# 3D Mesh Optimization Pipeline

This pipeline optimizes 3D meshes by reducing polygon count while preserving visual quality through texture baking.

## Features

- **Mesh Decimation**: Reduces polygon count by specified percentage
- **Smart UV Unwrapping**: Generates non-overlapping UV coordinates with proper island margins
- **Shrinkwrap Modifier**: Snaps low-poly mesh to high-poly surface
- **Texture Baking**: Bakes diffuse and normal maps from high-poly model

## Requirements

- Python 3.8+
- Required packages: `trimesh`, `numpy`, `opencv-python`, `Pillow`

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python optimized_mesh_pipeline.py
```

## Input Files

- `original.obj`: Original high-poly mesh
- `original_texture.png`: Original texture (UV wrapping)

## Output Files

- `optimized_texture.obj`: Optimized low-poly mesh
- `optimized_texture.png`: Baked diffuse texture

## Customization

You can modify the decimation ratio in `optimized_mesh_pipeline.py`:

```python
optimize_mesh_pipeline(
    original_obj_path="original.obj",
    original_texture_path="original_texture.png",
    output_obj_path="optimized_texture.obj",
    output_texture_path="optimized_texture.png",
    decimation_ratio=0.1  # Change this value (0.1 = 90% reduction)
)
```

## Testing

```bash
python test_pipeline.py
```

This will install dependencies, run the pipeline, and verify output files.