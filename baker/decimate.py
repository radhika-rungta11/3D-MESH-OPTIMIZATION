import fast_simplification
import trimesh

def decimate_mesh(mesh, ratio=0.1):
    """
    Decimates the geometry quadricly using edge collapses down to a percentage.
    Equivalent to Blender's Decimation modifier algorithm natively in Python.
    """
    target_count = int(len(mesh.faces) * ratio)
    print(f"Decimating mesh from {len(mesh.faces)} faces down to {target_count} ({ratio*100:.1f}%)...")
    
    # Run the high-performance C++ wrapped quadric decimation
    new_vertices, new_faces = fast_simplification.simplify(
        mesh.vertices, 
        mesh.faces, 
        target_count=target_count
    )
    
    decimated = trimesh.Trimesh(vertices=new_vertices, faces=new_faces, process=False)
    print(f"Decimation complete. New face count: {len(decimated.faces)}")
    
    return decimated
