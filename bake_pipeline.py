import argparse
import os
import sys
from PIL import Image

# Import baker modules
from baker.mesh_io import load_mesh, extract_texture, save_texture
from baker.uv_unwrap import generate_uvs, _uvs_are_valid
from baker.shrinkwrap import apply_shrinkwrap
from baker.alignment import align_meshes
from baker.surface_projection import map_target_pixels_to_source
from baker.decimate import decimate_mesh
from baker.texture_bake import bake_diffuse
from baker.normal_bake import bake_normal
from baker.utils import dilate_texture
from baker.export import export_textured_mesh
import trimesh

def parse_args():
    parser = argparse.ArgumentParser(description="No-Blender 3D Mesh Optimization and Texture Pipeline")
    parser.add_argument("--source", required=True, help="Path to high-poly original.obj")
    parser.add_argument("--source_tex", required=False, help="Path to original 2D wrap texture (if MTL fails or is missing)")
    parser.add_argument("--target", required=False, help="Path to low-poly optimized.obj (Optional: if ignored, script auto-decimates the source mesh)")
    parser.add_argument("--decimate_ratio", type=float, default=0.1, help="If NO target is provided, ratio of original faces to preserve (e.g. 0.1 = 10%%)")
    parser.add_argument("--out_dir", required=True, help="Directory to save the outputs")
    parser.add_argument("--tex_size", type=int, default=1024, help="Resolution of the target baked texture map")
    parser.add_argument("--align", action="store_true", help="Automatically align target to source using ICP before baking")
    parser.add_argument("--dilation", type=int, default=4, help="Pixels to dilate/pad UV texture margins to hide seams")
    parser.add_argument(
        "--output_name",
        default="optimized_texture",
        help="Base file name for final OBJ/GLB exports (default: optimized_texture)"
    )
    parser.add_argument(
        "--keep_target_uv",
        action="store_true",
        help="Keep existing target UVs when they pass validation. By default UVs are regenerated with xatlas."
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    # 1. Load Source Mesh
    print("=== Step 1: Loading Source ===")
    source_mesh = load_mesh(args.source)
    
    if args.source_tex and os.path.exists(args.source_tex):
        source_img = Image.open(args.source_tex)
        print(f"Loaded explicit source texture from: {args.source_tex}")
    else:
        source_img = extract_texture(source_mesh)
        
    if source_img is None:
         print("ERROR: Source mesh has no material texture attached, and no --source_tex was provided.")
         sys.exit(1)
         
    # 1.5 Auto-Validate source baseline
    print("\n=== Step 1.5: Auto-exporting Original Baseline ===")
    export_textured_mesh(source_mesh, args.out_dir, "original_preview")
         
    # 2. Load or Create Target Mesh
    print("\n=== Step 2: Target Optimization ===")
    if args.target and os.path.exists(args.target):
        print(f"Loading user-provided target mesh: {args.target}")
        target_mesh = load_mesh(args.target)
    else:
        print("No target provided. Auto-Decimating the source mesh natively...")
        target_mesh = decimate_mesh(source_mesh, ratio=args.decimate_ratio)
        
    # 2.5 Shrinkwrap Target to Source precisely matching paper logic
    target_mesh = apply_shrinkwrap(target_mesh, source_mesh)
    
    # 3. Generate UVs if needed
    print("\n=== Step 3: Verifying UVs ===")
    has_uv = hasattr(target_mesh.visual, 'uv') and target_mesh.visual.uv is not None and len(target_mesh.visual.uv) > 0
    if not has_uv:
        print("Target has no UVs. Generating UVs.")
        target_mesh = generate_uvs(target_mesh)
    else:
        existing_uv = target_mesh.visual.uv
        if args.keep_target_uv and _uvs_are_valid(existing_uv, target_mesh.faces):
            print("Target UVs are valid and --keep_target_uv is enabled. Reusing existing UVs.")
        else:
            print("Regenerating target UVs with xatlas for robust non-overlapping unwrap.")
            target_mesh = generate_uvs(target_mesh)
        
    # 4. Align
    print("\n=== Step 4: Alignment ===")
    if args.align:
        target_mesh = align_meshes(source_mesh, target_mesh)
        
    # 5. Projection Mapping
    print("\n=== Step 5: Surface Projection / Raycasting ===")
    mapping_uvs = map_target_pixels_to_source(target_mesh, source_mesh, tex_size=args.tex_size)
    
    # 6. Diffuse Bake
    print("\n=== Step 6: Texture Bake ===")
    baked_array, valid_mask = bake_diffuse(mapping_uvs, source_img, tex_size=args.tex_size)
    
    # 7. Dilation
    print("\n=== Step 7: Dilation / Padding ===")
    dilated_array = dilate_texture(baked_array, valid_mask, dilation_pixels=args.dilation)
    
    # Save the baked texure immediately so the material can reference its absolute path during export
    diffuse_path = os.path.join(args.out_dir, "baked_diffuse.png")
    save_texture(dilated_array, diffuse_path)
    
    # Optional Normal Bake
    # print("\n=== Step 8: Normal Bake ===")
    # normal_array = bake_normal(None, None, tex_size=args.tex_size)
    # normal_path = os.path.join(args.out_dir, "baked_normal.png")
    # save_texture(normal_array, normal_path)
    
    print("\n=== Step 9: Exporting ===")
    # Construct proper PBR Material for the exported mesh
    # Using PBRMaterial with 0 metallic prevents standard GLB viewers from rendering it completely black
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.open(diffuse_path),
        metallicFactor=0.0,
        roughnessFactor=0.8
    )
    # The new target visual incorporates the baked material
    new_visual = trimesh.visual.TextureVisuals(
        uv=target_mesh.visual.uv,
        material=material
    )
    target_mesh.visual = new_visual
    
    export_textured_mesh(target_mesh, args.out_dir, args.output_name)
    
    print(f"\nPipeline Complete! Outputs saved in: {args.out_dir}")

if __name__ == "__main__":
    main()
