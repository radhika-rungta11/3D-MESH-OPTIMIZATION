import xatlas
import trimesh
import numpy as np


def _uvs_are_valid(uv, faces):
    """
    Heuristic checks to decide whether existing UVs are usable for baking.
    Returns False if UVs look like a degenerate cylindrical/grid projection.
    """
    if uv is None or len(uv) == 0:
        return False

    # Check 1: All U values are the same (collapsed UV)
    u_range = uv[:, 0].max() - uv[:, 0].min()
    v_range = uv[:, 1].max() - uv[:, 1].min()
    if u_range < 0.01 or v_range < 0.01:
        print("  UV check FAILED: UV range is too small (collapsed UV).")
        return False

    # Check 2: Detect cylindrical/grid UVs where many vertices share U=0
    # (common artifact from naive cylindrical unwrap)
    u_zero_frac = np.mean(uv[:, 0] < 0.001)
    if u_zero_frac > 0.05:
        print(f"  UV check FAILED: {100*u_zero_frac:.1f}% of vertices have U≈0 (cylindrical UV seam artifact).")
        return False

    # Check 3: Detect if UV islands overlap heavily (bad atlas)
    # Sample a subset of face UV areas; if many are near-zero, the atlas is degenerate
    if faces is not None and len(faces) > 0:
        uv0 = uv[faces[:, 0]]
        uv1 = uv[faces[:, 1]]
        uv2 = uv[faces[:, 2]]
        # Compute 2D triangle areas in UV space
        cross = (uv1 - uv0)[:, 0] * (uv2 - uv0)[:, 1] - \
                (uv1 - uv0)[:, 1] * (uv2 - uv0)[:, 0]
        areas = np.abs(cross) * 0.5
        zero_area_frac = np.mean(areas < 1e-8)
        if zero_area_frac > 0.3:
            print(f"  UV check FAILED: {100*zero_area_frac:.1f}% of UV triangles have near-zero area.")
            return False

    return True


def generate_uvs(mesh):
    """
    Generates non-overlapping UV coordinates for the target mesh using xatlas.
    Because splitting UV seams duplicates vertices, a new Trimesh object is returned.
    Always re-generates UVs to ensure a proper atlas (ignores any existing UVs).
    """
    print("Generating UV coordinates using xatlas...")

    # The mesh must have triangles
    if len(mesh.faces) == 0:
        raise ValueError("Mesh has no faces. Cannot unwrap.")

    # Create explicit Atlas to simulate Blender's Smart UV Island Margin 0.02
    atlas = xatlas.Atlas()
    atlas.add_mesh(mesh.vertices, mesh.faces)
    
    pack_options = xatlas.PackOptions()
    # Island margin equivalent to prevent "black hole" texture bleeding
    pack_options.padding = 4 
    
    atlas.generate(pack_options=pack_options)
    vmapping, indices, uvs = atlas[0]

    # vmapping tells us which original vertex each new vertex corresponds to
    new_vertices = mesh.vertices[vmapping]

    # Create the new mesh with remapped vertices
    new_mesh = trimesh.Trimesh(
        vertices=new_vertices,
        faces=indices,
        process=False
    )

    # Ensure UVs are float32 in [0, 1]
    uvs = uvs.astype(np.float32)
    uvs = np.clip(uvs, 0.0, 1.0)

    # Assign UVs via TextureVisuals
    material = trimesh.visual.material.SimpleMaterial()
    new_visuals = trimesh.visual.TextureVisuals(
        uv=uvs,
        material=material
    )
    new_mesh.visual = new_visuals

    print(f"UV unwrapping complete.")
    print(f"  Vertices: {len(mesh.vertices)} → {len(new_mesh.vertices)}")
    print(f"  Faces:    {len(mesh.faces)} → {len(new_mesh.faces)}")
    print(f"  UV range: min={uvs.min(axis=0)}, max={uvs.max(axis=0)}")

    return new_mesh
