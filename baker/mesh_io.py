import trimesh
from PIL import Image
import os
import numpy as np

def load_mesh(filepath):
    """
    Load a mesh using trimesh. Returns a trimesh.Trimesh object.
    It attempts to load the texture mapping if available.
    """
    print(f"Loading mesh: {filepath}")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Mesh file not found: {filepath}")

    mesh = trimesh.load(filepath, process=False)

    # If the scene contains multiple meshes, concatenate them
    if isinstance(mesh, trimesh.Scene):
        if len(mesh.geometry) == 0:
            raise ValueError("Scene is empty.")
        elif len(mesh.geometry) == 1:
            mesh = list(mesh.geometry.values())[0]
        else:
            mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    # Remove unreferenced vertices to clean up the data
    mesh.remove_unreferenced_vertices()
    return mesh


def extract_texture(mesh):
    """
    Extracts the primary diffuse texture from a trimesh object.
    Returns a PIL Image, or None if not found.

    NOTE: If the OBJ's MTL file is missing, trimesh will load a tiny placeholder
    image. This function detects that and returns None so the caller can fall back
    to an explicit --source_tex path.
    """
    if hasattr(mesh.visual, 'material'):
        material = mesh.visual.material

        # PBR material
        if hasattr(material, 'baseColorTexture') and material.baseColorTexture is not None:
            img = material.baseColorTexture
            if hasattr(img, 'image'):
                img = img.image
            if isinstance(img, Image.Image) and img.size[0] > 4 and img.size[1] > 4:
                print(f"Extracted baseColorTexture: {img.size}")
                return img

        # Simple material
        if hasattr(material, 'image') and material.image is not None:
            img = material.image
            # Reject tiny placeholder images (trimesh creates 2x2 when MTL is missing)
            if img.size[0] <= 4 and img.size[1] <= 4:
                print("Warning: Material image is a tiny placeholder (MTL likely missing). "
                      "Use --source_tex to provide the real texture.")
                return None
            print(f"Extracted material image: {img.size}")
            return img

    print("Warning: No texture image could be extracted from the mesh material.")
    return None


def save_texture(img_array_or_pil, filepath):
    """
    Saves an image array (RGB/RGBA numpy) or PIL Image to disk.
    """
    if isinstance(img_array_or_pil, np.ndarray):
        img_array_or_pil = np.clip(img_array_or_pil, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array_or_pil)
    else:
        img = img_array_or_pil

    img.save(filepath)
    print(f"Saved texture to: {filepath}")
