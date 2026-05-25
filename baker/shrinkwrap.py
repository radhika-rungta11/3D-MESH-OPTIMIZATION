import trimesh

def apply_shrinkwrap(target_mesh, source_mesh):
    """
    Simulates Blender's Shrinkwrap Modifier (Nearest Surface Point mode).
    Takes the vertices of the low-poly target_mesh and statically snaps them
    to the absolute closest geometrical point on the high-poly source_mesh surface.
    """
    print("Applying Shrinkwrap Modifier...")
    print(f"Target (optimized) vertex count before wrap: {len(target_mesh.vertices)}")
    
    # trimesh.proximity.closest_point efficiently finds the exact point on the surface
    # polygons of the source mesh (uses R-Tree if available, which is extremely fast)
    closest_points, distances, triangle_id = trimesh.proximity.closest_point(source_mesh, target_mesh.vertices)
    
    # Snap! Overwrite the target vertices 
    target_mesh.vertices = closest_points
    
    print(f"Shrinkwrap applied. Max vertex snap distance: {distances.max():.6f}")
    return target_mesh
