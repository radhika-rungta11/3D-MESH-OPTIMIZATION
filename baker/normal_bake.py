import numpy as np
import trimesh

def compute_tangent_space(mesh):
    """
    Computes tangent and bitangent vectors for the mesh vertices.
    """
    vertices = mesh.vertices
    faces = mesh.faces
    uvs = mesh.visual.uv
    normals = mesh.vertex_normals

    tangents = np.zeros_like(vertices)
    bitangents = np.zeros_like(vertices)
    
    for face in faces:
        v0, v1, v2 = vertices[face]
        uv0, uv1, uv2 = uvs[face]
        
        edge1 = v1 - v0
        edge2 = v2 - v0
        duv1 = uv1 - uv0
        duv2 = uv2 - uv0
        
        f = 1.0 / (duv1[0] * duv2[1] - duv2[0] * duv1[1] + 1e-8)
        
        tangent = f * (duv2[1] * edge1 - duv1[1] * edge2)
        bitangent = f * (-duv2[0] * edge1 + duv1[0] * edge2)
        
        tangents[face] += tangent
        bitangents[face] += bitangent
        
    # Orthogonalize and normalize
    for i in range(len(vertices)):
        n = normals[i]
        t = tangents[i]
        
        # Gram-Schmidt orthogonalize
        t = t - n * np.dot(n, t)
        t /= (np.linalg.norm(t) + 1e-8)
        
        # Calculate bitangent sign
        # b_calc = np.cross(n, t)
        # if np.dot(b_calc, bitangents[i]) < 0:
        #    b_calc = -b_calc
        
        tangents[i] = t
        bitangents[i] = np.cross(n, t) # Simple bitangent
        
    return tangents, bitangents

def bake_normal(target_mesh, mapping_dict, tex_size=1024):
    """
    Generates a high-quality normal map from projected source normals.
    mapping_dict comes from surface_projection.py
    """
    print("Baking high-quality normal map...")
    
    valid_mask = mapping_dict["valid"]
    source_norms = mapping_dict["source_norm"]
    target_norms = mapping_dict["target_norm"]
    
    # Initialize normal map with neutral value (0.5, 0.5, 1.0) -> RGB (128, 128, 255)
    normal_map = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    normal_map[:, :] = [0.5, 0.5, 1.0]

    # Compute tangent space for target mesh
    print("Computing target tangent space...")
    target_tangents_v, target_bitangents_v = compute_tangent_space(target_mesh)
    
    # We need to interpolate these across the surface as well
    # For now, let's simplify and use the same barycentric interpolation logic
    # Actually, we already have target_norm per pixel. 
    # To get tangent/bitangent per pixel, we can compute them from target_norm 
    # OR interpolate correctly. Let's do a fast approximation:
    # Compute tangent space basis for each pixel using the target normal
    
    # Indices of valid pixels
    yy, xx = np.where(valid_mask)
    if len(yy) == 0:
        return (normal_map * 255).astype(np.uint8)

    # Sample data for valid pixels
    s_n = source_norms[yy, xx]
    t_n = target_norms[yy, xx]
    
    # Compute a consistent tangent space for each pixel based on target normal
    # We use a simple method to find a tangent: cross product with a non-parallel vector
    up = np.array([0, 1, 0], dtype=np.float32)
    # If normal is near 'up', use 'forward'
    is_up = np.abs(np.dot(t_n, up)) > 0.99
    up_vecs = np.where(is_up[:, None], np.array([0, 0, 1], dtype=np.float32), up)
    
    t_t = np.cross(up_vecs, t_n)
    t_t /= np.linalg.norm(t_t, axis=1, keepdims=True) + 1e-8
    t_b = np.cross(t_n, t_t)
    
    # Project s_n into this tangent space
    # n_tangent = dot(s_n, t_t)
    # n_bitangent = dot(s_n, t_b)
    # n_normal = dot(s_n, t_n)
    
    ts_x = np.einsum('ij,ij->i', s_n, t_t)
    ts_y = np.einsum('ij,ij->i', s_n, t_b)
    ts_z = np.einsum('ij,ij->i', s_n, t_n)
    
    # Re-normalize extracted normal
    ts_norm = np.column_stack((ts_x, ts_y, ts_z))
    ts_norm /= np.linalg.norm(ts_norm, axis=1, keepdims=True) + 1e-8
    
    # Encode to RGB
    normal_map[yy, xx] = ts_norm * 0.5 + 0.5
    
    # Convert to uint8
    normal_map_uint8 = (np.clip(normal_map, 0, 1) * 255).astype(np.uint8)
    
    print("Normal baking complete.")
    return normal_map_uint8
