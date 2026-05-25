import trimesh
import numpy as np
from PIL import Image
import os
from baker.uv_unwrap import generate_uvs
from baker.surface_projection import map_target_pixels_to_source
from baker.texture_bake import bake_diffuse
from baker.normal_bake import bake_normal
from baker.utils import dilate_texture

def verify_pipeline(original_obj_path, original_texture_path, tex_size=1024):
    """
    Verifies the UV unwrapping and baking logic by applying it to the ORIGINAL mesh.
    It takes the original mesh, unwraps it with xatlas, and bakes its own texture back onto it.
    If the result matches the original, the pipeline logic is correct.
    """
    print(f"\n{'='*50}")
    print("STARTING PIPELINE VERIFICATION (ROUND-TRIP TEST)")
    print(f"{'='*50}")

    output_obj_path = "original_rebaked.obj"
    output_diffuse_path = "original_rebaked_diffuse.png"
    output_normal_path = "original_rebaked_normal.png"

    # 1. Load original
    print(f"Loading {original_obj_path}...")
    original_mesh = trimesh.load(original_obj_path, process=False)
    original_texture_pil = Image.open(original_texture_path)

    # 2. Generate NEW UVs for the ORIGINAL mesh (Smart UV projection)
    # This verifies xatlas works correctly on the high-poly 
    print("Generating new UVs for high-poly mesh...")
    unwrapped_mesh = generate_uvs(original_mesh)

    # 3. Surface projection (high-poly to itself)
    # This verifies the barycentric projection and mapping logic
    print("Mapping pixels from original UVs to new xatlas UVs...")
    mapping_dict = map_target_pixels_to_source(unwrapped_mesh, original_mesh, tex_size=tex_size)
    valid_mask = mapping_dict["valid"]

    # 4. Bake Diffuse
    print("Baking diffuse...")
    diffuse_texture, _ = bake_diffuse(mapping_dict["uv"], original_texture_pil, tex_size=tex_size)
    diffuse_texture = dilate_texture(diffuse_texture, valid_mask, dilation_pixels=4)

    # 4b. Bake Checkerboard (for geometry verification)
    print("Baking checkerboard for geometry verification...")
    checker = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    grid_size = 32
    for i in range(0, tex_size, grid_size):
        for j in range(0, tex_size, grid_size):
            if (i // grid_size + j // grid_size) % 2 == 0:
                checker[i:i+grid_size, j:j+grid_size] = [200, 200, 200]
            else:
                checker[i:i+grid_size, j:j+grid_size] = [50, 50, 50]
    
    # Sample original texture but with a checkerboard applied to IT to see if it's right
    # Actually, let's just bake a pure checkerboard using the TARGET UVs
    # Wait, the checkerboard should be on the SOURCE textured space to see if projection works
    src_w, src_h = original_texture_pil.size
    src_checker = np.zeros((src_h, src_w, 3), dtype=np.uint8)
    s_grid = src_w // 16
    for i in range(0, src_h, s_grid):
        for j in range(0, src_w, s_grid):
            if (i // s_grid + j // s_grid) % 2 == 0:
                src_checker[i:i+s_grid, j:j+s_grid] = [255, 0, 0] # Red-ish
            else:
                src_checker[i:i+s_grid, j:j+s_grid] = [0, 0, 255] # Blue-ish
    
    checker_baked, _ = bake_diffuse(mapping_dict["uv"], Image.fromarray(src_checker), tex_size=tex_size)
    Image.fromarray(checker_baked).save("original_rebaked_checker.png")
    print("Saved original_rebaked_checker.png")

    # 5. Bake Normal (high-poly normals to new tangent space)
    print("Baking normals...")
    normal_texture = bake_normal(unwrapped_mesh, mapping_dict, tex_size=tex_size)
    normal_texture = dilate_texture(normal_texture, valid_mask, dilation_pixels=4)

    # 6. Save results
    unwrapped_mesh.visual.material.image = Image.fromarray(diffuse_texture)
    print(f"Saving {output_obj_path}...")
    unwrapped_mesh.export(output_obj_path)
    
    Image.fromarray(diffuse_texture).save(output_diffuse_path)
    Image.fromarray(normal_texture).save(output_normal_path)

    # 7. EXTREME DEBUG: Save a scatter plot of where we sampled the source texture
    print("Generating UV debug scatter plot...")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10,10))
    plt.imshow(original_texture_pil)
    
    # Sample 5000 random valid points to avoid clutter
    uvs = mapping_dict["uv"].reshape(-1, 2)
    valid_pts = uvs[mapping_dict["valid"].flatten()]
    if len(valid_pts) > 5000:
        idx = np.random.choice(len(valid_pts), 5000, replace=False)
        valid_pts = valid_pts[idx]
    
    # Plot - remember V is usually inverted in matplotlib vs UV space if V=0 is bottom
    # We'll plot correctly based on the bake logic
    src_w, src_h = original_texture_pil.size
    plt.scatter(valid_pts[:, 0] * src_w, (1 - valid_pts[:, 1]) * src_h, s=1, c='red', alpha=0.5, label='Sampled Points')
    plt.title("UV Sampling Debug (Red dots = where we sampled the original texture)")
    plt.savefig("debug_uv_sampling.png")
    print("Saved debug_uv_sampling.png")

    print(f"\n{'='*50}")
    print("VERIFICATION COMPLETE!")
    print(f"Check {output_obj_path} and its textures.")
    print(f"Look at debug_uv_sampling.png to see if sampling points match the bottle features.")
    print(f"{'='*50}")

if __name__ == "__main__":
    verify_pipeline(
        original_obj_path="original.obj",
        original_texture_path="original_texture.png",
        tex_size=1024
    )
