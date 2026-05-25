import numpy as np
import cv2
from PIL import Image

def bake_diffuse(mapping, source_image_pil, tex_size=1024):
    """
    Takes the computed (H,W,2) UV mapping and samples the original texture.
    Returns baked image as a numpy RGB array.
    """
    print("Baking diffuse texture...")
    if source_image_pil is None:
        raise ValueError("Source image is None. Cannot bake diffuse.")
        
    src_img = np.array(source_image_pil.convert('RGB'))
    src_h, src_w, _ = src_img.shape
    
    # Mapping contains UVs [0,1]. Convert to pixel coordinates [0, src_h-1] / src_w-1
    # Note: UV space origin is usually bottom-left for OBJ / MTL. Image is top-left.
    # Trimesh usually loads bottom-left UVs. 
# Handle UV coordinate system conversion properly
    # Check if we need to flip V coordinate based on texture format
    # Common formats: OBJ (bottom-left), USDZ (top-left), PNG (top-left)
    # Try to detect format from file extension or metadata

    map_u = mapping[:, :, 0]
    map_v = mapping[:, :, 1]

    # Create valid mask
    valid = map_u >= 0.0

    # Convert UV to Cartesian image pixel coordinates
    # For most modern formats (USDZ, PNG), V=0 is top of image
    # For OBJ/MTL formats, V=0 is bottom of image
    # We'll try both and see which gives better results
    map_x = map_u * (src_w - 1)
    map_y = map_v * (src_h - 1)

    # Try both coordinate systems and choose the one with better coverage
    # First try top-left (V=0 at top)
    baked_top = cv2.remap(src_img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    # Then try bottom-left (V=0 at bottom) - Standard for OBJ
    map_y_flipped = (1.0 - map_v) * (src_h - 1)
    baked_bottom = cv2.remap(src_img, map_x, map_y_flipped, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))

    # Calculate coverage (ignoring black pixels from source and map)
    # Use a small threshold to avoid counting near-black pixels from interpolation
    valid_top = (baked_top.sum(axis=2) > 0.01) & valid
    valid_bottom = (baked_bottom.sum(axis=2) > 0.01) & valid

    score_top = valid_top.sum()
    score_bottom = valid_bottom.sum()
    
    print(f"Bake coverage scores - Top-left: {score_top}, Bottom-left: {score_bottom}")

    # For OBJ files, Bottom-left is 99% of the time the correct one.
    # If scores are close, default to bottom-left.
    if score_top > score_bottom * 1.1: # Only use top if significantly better
        print("Using top-left UV orientation")
        final_map_y = map_y
    else:
        print("Using bottom-left UV orientation (OBJ standard)")
        final_map_y = map_y_flipped
    
    # Final remap with the chosen orientation
    # Ensure invalid pixels (unmapped by target UVs) are set to -1
    map_x_final = np.where(valid, map_x, -1).astype(np.float32)
    map_y_final = np.where(valid, final_map_y, -1).astype(np.float32)
    
    baked = cv2.remap(src_img, map_x_final, map_y_final, 
                     interpolation=cv2.INTER_LINEAR, 
                     borderMode=cv2.BORDER_CONSTANT, 
                     borderValue=(0,0,0))
    
    return baked, valid
