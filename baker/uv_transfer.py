import numpy as np
import trimesh

def transfer_uvs(target_mesh, source_mesh):
    """
    Transfers UV coordinates from high-poly source_mesh to target_mesh
    by projecting target vertices onto the source surface.
    """
    print(f"Transferring UVs from source ({len(source_mesh.vertices)} vertices) to target ({len(target_mesh.vertices)} vertices)...")
    
    # 1. Ensure source has UVs
    if not hasattr(source_mesh.visual, 'uv') or source_mesh.visual.uv is None:
        raise ValueError("Source mesh has no UV coordinates to transfer.")
    
    source_uvs = source_mesh.visual.uv
    source_faces = source_mesh.faces
    source_vertices = source_mesh.vertices
    
    # 2. Find closest points on source surface for each target vertex
    # Returns: closest_points, distances, face_indices
    closest_pts, _, face_ids = source_mesh.nearest.on_surface(target_mesh.vertices)
    
    # 3. Calculate barycentric coordinates for each projection
    # Standard formula for barycentric coords on a triangle
    # Vectors from vertex A of the hit source triangle
    A = source_vertices[source_faces[face_ids, 0]]
    B = source_vertices[source_faces[face_ids, 1]]
    C = source_vertices[source_faces[face_ids, 2]]
    
    v0 = B - A
    v1 = C - A
    v2 = closest_pts - A
    
    d00 = np.einsum('ij,ij->i', v0, v0)
    d01 = np.einsum('ij,ij->i', v0, v1)
    d11 = np.einsum('ij,ij->i', v1, v1)
    d20 = np.einsum('ij,ij->i', v2, v0)
    d21 = np.einsum('ij,ij->i', v2, v1)
    
    denom = d00 * d11 - d01 * d01
    # Avoid division by zero for degenerate triangles
    denom[denom == 0] = 1e-8
    
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    
    # 4. Interpolate UVs
    UV_A = source_uvs[source_faces[face_ids, 0]]
    UV_B = source_uvs[source_faces[face_ids, 1]]
    UV_C = source_uvs[source_faces[face_ids, 2]]
    
    interpolated_uv = (u[:, None] * UV_A + 
                      v[:, None] * UV_B + 
                      w[:, None] * UV_C)
    
    # 5. Apply to target mesh
    target_mesh.visual = trimesh.visual.TextureVisuals(uv=interpolated_uv)
    
    print("UV transfer complete.")
    return target_mesh
