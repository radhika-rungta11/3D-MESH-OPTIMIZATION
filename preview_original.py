import argparse
import trimesh
from PIL import Image

def main():
    parser = argparse.ArgumentParser(description="Debug script to export original mesh with texture as GLB")
    parser.add_argument("--source", required=True, help="Path to original.obj")
    parser.add_argument("--source_tex", required=True, help="Path to texture image")
    parser.add_argument("--out", default="original_preview.glb", help="Output GLB path")
    args = parser.parse_args()

    print(f"Loading {args.source}...")
    mesh = trimesh.load(args.source, process=False)
    
    if not hasattr(mesh.visual, 'uv') or mesh.visual.uv is None:
        print("ERROR: Original mesh has no UV coordinates! Texture cannot be applied.")
        return

    print(f"Applying texture {args.source_tex}...")
    img = Image.open(args.source_tex)
    
    # Using PBR Material to avoid black-renders in standard glTF viewers
    # Standard SimpleMaterial can default to 1.0 metallic in some engines, causing black renders.
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=img,
        metallicFactor=0.0,
        roughnessFactor=0.8
    )
    
    mesh.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=material)
    
    print(f"Exporting to {args.out}...")
    mesh.export(args.out)
    print("Done! Open this file to verify the original wraps correctly.")

if __name__ == "__main__":
    main()
