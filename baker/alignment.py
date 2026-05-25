import trimesh
from trimesh.registration import icp

def align_meshes(source_mesh, target_mesh, samples=5000):
    """
    Aligns target_mesh to source_mesh using Iterative Closest Point.
    Returns a transformed target_mesh.
    """
    print("Aligning target mesh to source mesh using ICP...")
    # Sample points on both meshes to use for ICP
    source_pts = source_mesh.sample(samples)
    target_pts = target_mesh.sample(samples)
    
    # Run ICP
    transform, transformed_pts, cost = icp(target_pts, source_pts, max_iterations=50)
    
    print(f"Alignment complete. Error cost: {cost:.6f}")
    
    # Apply transformation matrix to the target mesh (it alters the object in place, 
    # but we can return it anyway).
    target_mesh.apply_transform(transform)
    
    return target_mesh
