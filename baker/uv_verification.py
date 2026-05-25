import numpy as np
import cv2
from PIL import Image
import trimesh
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def apply_uvs_to_mesh(mesh, uvs):
    """
    Applies UV coordinates to a mesh by creating a new mesh with remapped vertices.
    This simulates the UV mapping process to verify texture preservation.
    """
    print("Applying UVs to mesh for verification...")

    # Create explicit Atlas to simulate UV mapping
    atlas = trimesh.creation.Atlas()
    atlas.add_mesh(mesh.vertices, mesh.faces)

    # Pack with padding to prevent texture bleeding
    pack_options = trimesh.creation.PackOptions()
    pack_options.padding = 4
    atlas.generate(pack_options=pack_options)

    # Get the remapped vertices and UVs
    vmapping, indices, new_uvs = atlas[0]

    # Create new mesh with remapped vertices
    new_vertices = mesh.vertices[vmapping]
    new_mesh = trimesh.Trimesh(
        vertices=new_vertices,
        faces=indices,
        process=False
    )

    # Assign UVs
    material = trimesh.visual.material.SimpleMaterial()
    new_visuals = trimesh.visual.TextureVisuals(
        uv=new_uvs,
        material=material
    )
    new_mesh.visual = new_visuals

    print(f"UV application complete. Vertices: {len(mesh.vertices)} → {len(new_mesh.vertices)}")
    return new_mesh

def bake_texture_with_uvs(mesh, source_image_pil, tex_size=1024):
    """
    Bakes a texture using the mesh's UV coordinates.
    This simulates how the texture would look when applied to the mesh.
    """
    print("Baking texture using UVs for verification...")

    if source_image_pil is None:
        raise ValueError("Source image is None. Cannot bake texture.")

    src_img = np.array(source_image_pil.convert('RGB'))
    src_h, src_w, _ = src_img.shape

    # Get UV coordinates from mesh
    uvs = mesh.visual.uv

    # Convert UVs to pixel coordinates
    map_u = uvs[:, 0] * (src_w - 1)
    map_v = uvs[:, 1] * (src_h - 1)

    # Handle coordinate system conversion
    map_y_flipped = (1.0 - uvs[:, 1]) * (src_h - 1)

    # Create valid mask
    valid = map_u >= 0.0

    # Remap using both coordinate systems and choose best
    baked_top = cv2.remap(src_img, map_u, map_v, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    baked_bottom = cv2.remap(src_img, map_u, map_y_flipped, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))

    # Choose the one with more valid pixels
    valid_top = baked_top.sum(axis=2) > 0
    valid_bottom = baked_bottom.sum(axis=2) > 0

    if valid_top.sum() > valid_bottom.sum():
        baked = baked_top
    else:
        baked = baked_bottom

    return baked

def verify_uv_mapping(original_mesh, original_texture, optimized_mesh, tex_size=1024):
    """
    Verifies UV mapping by applying UVs to original mesh and comparing with original texture.
    Returns PSNR, SSIM, and visual difference metrics.
    """
    print("Starting UV mapping verification...")

    # Step 1: Apply optimized UVs to original mesh
    print("Applying optimized UVs to original mesh...")
    verification_mesh = apply_uvs_to_mesh(original_mesh, optimized_mesh.visual.uv)

    # Step 2: Bake texture using the new UVs
    print("Baking texture using new UVs...")
    baked_texture = bake_texture_with_uvs(verification_mesh, original_texture, tex_size)

    # Step 3: Compare with original texture
    print("Comparing baked texture with original texture...")
    original_texture_array = np.array(original_texture.convert('RGB'))
    baked_texture_array = baked_texture

    # Calculate PSNR
    psnr_value = psnr(original_texture_array, baked_texture_array)
    print(f"PSNR: {psnr_value:.2f} dB")

    # Calculate SSIM
    ssim_value = ssim(
        original_texture_array, baked_texture_array,
        data_range=original_texture_array.max() - original_texture_array.min(),
        multichannel=True
    )
    print(f"SSIM: {ssim_value:.4f}")

    # Calculate visual difference
    diff = np.abs(original_texture_array.astype(np.float32) - baked_texture_array.astype(np.float32))
    diff_norm = np.linalg.norm(diff, axis=2)

    # Create difference visualization
    diff_visual = (diff_norm / diff_norm.max() * 255).astype(np.uint8)
    diff_visual = np.stack([diff_visual, diff_visual, diff_visual], axis=2)

    # Create side-by-side comparison
    comparison = np.concatenate([
        original_texture_array,
        baked_texture_array,
        diff_visual
    ], axis=1)

    # Create verification report
    verification_report = {
        'psnr': psnr_value,
        'ssim': ssim_value,
        'pass_threshold': {
            'psnr': 30.0,  # dB
            'ssim': 0.95
        },
        'status': 'pass' if psnr_value >= 30.0 and ssim_value >= 0.95 else 'fail',
        'visual_comparison': comparison
    }

    print(f"UV Mapping Verification {'PASSED' if verification_report['status'] == 'pass' else 'FAILED'}")
    print(f"  PSNR: {psnr_value:.2f} dB (threshold: {verification_report['pass_threshold']['psnr']} dB)")
    print(f"  SSIM: {ssim_value:.4f} (threshold: {verification_report['pass_threshold']['ssim']})")

    return verification_report