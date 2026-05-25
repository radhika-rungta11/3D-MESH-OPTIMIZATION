import numpy as np
import trimesh
from tqdm import tqdm

def cartesian_to_barycentric(p, a, b, c):
    """
    Computes barycentric coordinates (u, v, w) for point p with respect to triangle (a, b, c).
    Supports vectorized points p of shape (N, 2) and a,b,c of shape (2,)
    """
    v0 = b - a
    v1 = c - a
    v2 = p - a
    
    d00 = np.dot(v0, v0)
    d01 = np.dot(v0, v1)
    d11 = np.dot(v1, v1)
    d20 = np.dot(v2, v0)
    d21 = np.dot(v2, v1)
    
    denom = d00 * d11 - d01 * d01
    
    # Catch division by zero
    if denom == 0 or np.isnan(denom):
        return np.zeros((p.shape[0], 3))
        
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    
    return np.column_stack((u, v, w))

def cartesian_to_barycentric_3d(P, A, B, C):
    """
    Compute barycentric coords for a 3D point P on a 3D triangle A, B, C
    P is (N, 3), A,B,C are (3,)
    """
    v0 = B - A
    v1 = C - A
    v2 = P - A
    
    d00 = np.dot(v0, v0)
    d01 = np.dot(v0, v1)
    d11 = np.dot(v1, v1)
    
    # We do a bit of broadcasting for Nx3 dotted with 3 vector
    d20 = np.dot(v2, v0)
    d21 = np.dot(v2, v1)
    
    denom = d00 * d11 - d01 * d01
    if denom == 0:
        return np.zeros((P.shape[0], 3))
        
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    
    return np.column_stack((u, v, w))

def map_target_pixels_to_source(target_mesh, source_mesh, tex_size=1024):
    """
    Returns a mapping dictionary containing arrays for baking.
    For each pixel (y, x) in the new texture, this determines its UV coordinates on the *source* texture,
    as well as normals and tangent space basis for high-quality normal baking.
    """
    print(f"Rasterizing target texture {tex_size}x{tex_size} to find mappings...")
    
    # Initialize output maps
    mapping_uv = np.full((tex_size, tex_size, 2), -1.0, dtype=np.float32)
    mapping_source_norm = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    mapping_target_norm = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    valid_mask = np.zeros((tex_size, tex_size), dtype=bool)
    
    # We will accumulate positions to query in batch for performance
    batch_coords = []
    batch_y = []
    batch_x = []
    batch_target_norm = []
    
    # Get required target arrays
    target_vertices = target_mesh.vertices
    target_faces = target_mesh.faces
    target_normals = target_mesh.vertex_normals
    
    if not hasattr(target_mesh.visual, 'uv') or target_mesh.visual.uv is None:
        raise ValueError("Target mesh lacks UVs. Generate them before projection.")
    target_uvs = target_mesh.visual.uv
    
    # 1. Rasterize target triangles
    for i in tqdm(range(len(target_faces)), desc="Rasterizing Target Triangles"):
        face = target_faces[i]
        
        # Get face 3D vertices and normals
        v0, v1, v2 = target_vertices[face]
        n0, n1, n2 = target_normals[face]
        
        # Get face UVs in range [0, 1]
        uv0, uv1, uv2 = target_uvs[face]
        
        # Scale to pixel coordinates
        px0 = uv0 * (tex_size - 1)
        px1 = uv1 * (tex_size - 1)
        px2 = uv2 * (tex_size - 1)
        
        # Find Bounding Box for the triangle in pixel space
        min_x = max(0, int(np.floor(min(px0[0], px1[0], px2[0]))))
        max_x = min(tex_size - 1, int(np.ceil(max(px0[0], px1[0], px2[0]))))
        min_y = max(0, int(np.floor(min(px0[1], px1[1], px2[1]))))
        max_y = min(tex_size - 1, int(np.ceil(max(px0[1], px1[1], px2[1]))))
        
        if min_x > max_x or min_y > max_y:
            continue
            
        # Create a grid of pixel centers
        x_indices = np.arange(min_x, max_x + 1)
        y_indices = np.arange(min_y, max_y + 1)
        xx, yy = np.meshgrid(x_indices, y_indices)
        
        # Flatten for vectorized dot products
        pts = np.column_stack((xx.flatten(), yy.flatten()))
        
        # Calculate Barycentric Coordinates
        bary = cartesian_to_barycentric(pts, px0, px1, px2)
        
        # Mask out pixels that are NOT inside the triangle (allowing tiny slop)
        inside_mask = (bary[:,0] >= -0.001) & (bary[:,1] >= -0.001) & (bary[:,2] >= -0.001)
        
        valid_bary = bary[inside_mask]
        valid_pts = pts[inside_mask]
        
        if len(valid_bary) == 0:
            continue
            
        # Interpolate 3D position and normal
        w0 = valid_bary[:, 0].reshape(-1, 1)
        w1 = valid_bary[:, 1].reshape(-1, 1)
        w2 = valid_bary[:, 2].reshape(-1, 1)
        
        interpolated_3d_pos = w0 * v0 + w1 * v1 + w2 * v2
        interpolated_norm = w0 * n0 + w1 * n1 + w2 * n2
        # Re-normalize interpolated normal
        interpolated_norm /= np.linalg.norm(interpolated_norm, axis=1, keepdims=True) + 1e-8
        
        batch_coords.extend(interpolated_3d_pos)
        batch_target_norm.extend(interpolated_norm)
        batch_x.extend(valid_pts[:, 0])
        batch_y.extend(valid_pts[:, 1])
        
    print(f"Total valid pixels rasterized: {len(batch_coords)}")
    
    if len(batch_coords) == 0:
         return {
             "uv": mapping_uv,
             "source_norm": mapping_source_norm,
             "target_norm": mapping_target_norm,
             "valid": valid_mask
         }
         
    # 2. Query nearest points on Source mesh (Shrinkwrap logic)
    print("Finding closest points on high-poly source mesh...")
    batch_coords = np.array(batch_coords)
    batch_target_norm = np.array(batch_target_norm)
    
    # trimesh handles the cKDTree under the hood
    # Returns points, distances, triangle_ids
    closest_pts, _, face_ids = source_mesh.nearest.on_surface(batch_coords)
    
    # 3. Retrieve Source UVs and Normals
    print("Calculating Source UV and Normal lookups...")
    
    source_uvs = source_mesh.visual.uv
    source_faces = source_mesh.faces
    source_vertices = source_mesh.vertices
    source_normals = source_mesh.vertex_normals
    
    if source_uvs is None or len(source_uvs) == 0:
        raise ValueError("Source mesh has no UV coordinates. Provide a correctly UV-unwrapped source mesh.")
    
    # Get the data of the hit source triangles
    hit_face_idx = face_ids
    
    # Vertices for barycentric calculation
    A = source_vertices[source_faces[hit_face_idx, 0]]
    B = source_vertices[source_faces[hit_face_idx, 1]]
    C = source_vertices[source_faces[hit_face_idx, 2]]
    
    # Normals for interpolation
    NA = source_normals[source_faces[hit_face_idx, 0]]
    NB = source_normals[source_faces[hit_face_idx, 1]]
    NC = source_normals[source_faces[hit_face_idx, 2]]
    
    # Compute 3D Barycentric coords on the source triangle to interpolate UV/Normal
    v0 = B - A
    v1 = C - A
    v2 = closest_pts - A
    
    d00 = np.einsum('ij,ij->i', v0, v0)
    d01 = np.einsum('ij,ij->i', v0, v1)
    d11 = np.einsum('ij,ij->i', v1, v1)
    d20 = np.einsum('ij,ij->i', v2, v0)
    d21 = np.einsum('ij,ij->i', v2, v1)
    
    denom = d00 * d11 - d01 * d01
    denom[denom == 0] = 1e-8
    
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    
    # Interpolate UVs
    UV_A = source_uvs[source_faces[hit_face_idx, 0]]
    UV_B = source_uvs[source_faces[hit_face_idx, 1]]
    UV_C = source_uvs[source_faces[hit_face_idx, 2]]
    
    interp_u = u.reshape(-1, 1) * UV_A[:, 0:1] + v.reshape(-1, 1) * UV_B[:, 0:1] + w.reshape(-1, 1) * UV_C[:, 0:1]
    interp_v = u.reshape(-1, 1) * UV_A[:, 1:2] + v.reshape(-1, 1) * UV_B[:, 1:2] + w.reshape(-1, 1) * UV_C[:, 1:2]
    final_source_uv = np.hstack((interp_u, interp_v))
    
    # Interpolate Normals
    interp_n = u.reshape(-1, 1) * NA + v.reshape(-1, 1) * NB + w.reshape(-1, 1) * NC
    interp_n /= np.linalg.norm(interp_n, axis=1, keepdims=True) + 1e-8
    
    # Write to mapping matrices
    mapping_uv[batch_y, batch_x] = final_source_uv
    mapping_source_norm[batch_y, batch_x] = interp_n
    mapping_target_norm[batch_y, batch_x] = batch_target_norm
    valid_mask[batch_y, batch_x] = True
    
    print("All mappings computed successfully.")
    return {
        "uv": mapping_uv,
        "source_norm": mapping_source_norm,
        "target_norm": mapping_target_norm,
        "valid": valid_mask
    }
