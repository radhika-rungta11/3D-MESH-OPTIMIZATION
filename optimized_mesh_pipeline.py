import trimesh
import numpy as np
from PIL import Image
import os
import argparse

# Import modular components from baker
from baker.decimate import decimate_mesh
from baker.uv_transfer import transfer_uvs
from baker.shrinkwrap import apply_shrinkwrap
from baker.surface_projection import map_target_pixels_to_source
from baker.texture_bake import bake_diffuse
from baker.normal_bake import bake_normal
from baker.utils import dilate_texture

def load_mesh(file_path):
    """Load mesh from file"""
    print(f"Loading mesh from {file_path}...")
    mesh = trimesh.load(file_path, process=False)
    print(f"Loaded mesh with {len(mesh.vertices)} vertices and {len(mesh.faces)} faces")
    return mesh

def save_texture(texture, file_path):
    """Save texture to file"""
    print(f"Saving texture to {file_path}...")
    img = Image.fromarray(texture)
    img.save(file_path)
    print(f"Texture saved to {file_path}")

def optimize_mesh_pipeline(original_obj_path, original_texture_path, output_base_name, decimation_ratio=0.1, tex_size=2048):
    """Main optimization pipeline with UV preservation"""
    print(f"\n{'='*50}")
    print("STARTING 3D MESH OPTIMIZATION PIPELINE (UV PRESERVATION)")
    print(f"{'='*50}")

    # Output paths
    output_obj_path = f"{output_base_name}.obj"
    output_diffuse_path = f"{output_base_name}_diffuse.png"
    output_normal_path = f"{output_base_name}_normal.png"

    # Step 1: Load original mesh and texture
    original_mesh = load_mesh(original_obj_path)
    # Ensure source has normals
    if not hasattr(original_mesh, 'vertex_normals') or len(original_mesh.vertex_normals) == 0:
        original_mesh.compute_normals()
        
    original_texture_pil = Image.open(original_texture_path)

    # Step 2: Decimate mesh
    decimated_mesh = decimate_mesh(original_mesh, ratio=decimation_ratio)

    # Step 3: Transfer ORIGINAL UVs (Instead of unwrapping)
    # This ensures the texture map layout matches original_texture.png
    print("Transferring original UV layout to decimated mesh...")
    decimated_mesh = transfer_uvs(decimated_mesh, original_mesh)

    # Step 4: Apply Shrinkwrap (Optional, improves surface matching)
    decimated_mesh = apply_shrinkwrap(decimated_mesh, original_mesh)

    # Step 5: Surface Projection (for Normal baking)
    # Even if we use original UVs, we need projection for high-quality Normals
    print("Mapping target pixels to source surface for normal baking...")
    mapping_dict = map_target_pixels_to_source(decimated_mesh, original_mesh, tex_size=tex_size)
    valid_mask = mapping_dict["valid"]

    # Step 6: Normal Baking (in the original UV space)
    print("Baking high-quality normal map...")
    normal_texture = bake_normal(decimated_mesh, mapping_dict, tex_size=tex_size)
    normal_texture = dilate_texture(normal_texture, valid_mask, dilation_pixels=4)

    # Step 7: Finalize Diffuse (Using original texture)
    # Since UVs are transferred, we can use the original texture image.
    # However, we resize it to the target resolution to maintain consistency.
    print(f"Finalizing output texture at {tex_size}x{tex_size}...")
    final_diffuse = original_texture_pil.resize((tex_size, tex_size), Image.LANCZOS)
    diffuse_array = np.array(final_diffuse.convert('RGB'))

    # Step 8: Save outputs
    print(f"Saving optimized mesh to {output_obj_path}...")
    # Update visuals to point to the new diffuse file
    decimated_mesh.visual.material.image = final_diffuse
    decimated_mesh.export(output_obj_path)
    
    save_texture(diffuse_array, output_diffuse_path)
    save_texture(normal_texture, output_normal_path)

    print(f"\n{'='*50}")
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"Mesh:    {output_obj_path}")
    print(f"Diffuse: {output_diffuse_path}")
    print(f"Normal:  {output_normal_path}")
    print("The texture layout now matches your original file.")
    print(f"{'='*50}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimize 3D mesh while preserving UV layout")
    parser.add_argument("--input_obj", default="original.obj", help="Path to input high-poly OBJ")
    parser.add_argument("--input_tex", default="original_texture.png", help="Path to input texture")
    parser.add_argument("--output", default="optimized_texture", help="Base name for output files")
    parser.add_argument("--ratio", type=float, default=0.1, help="Decimation ratio (0.1 = 10%% faces)")
    parser.add_argument("--res", type=int, default=2048, help="Texture resolution")
    
    args = parser.parse_args()
    
    optimize_mesh_pipeline(
        original_obj_path=args.input_obj,
        original_texture_path=args.input_tex,
        output_base_name=args.output,
        decimation_ratio=args.ratio,
        tex_size=args.res
    )