import os
import trimesh

def export_textured_mesh(mesh, out_dir, base_name="optimized_textured"):
    """
    Exports a clean OBJ with its corresponding .MTL and .PNG texture.
    Also exports a .GLB file which embeds the texture directly!
    """
    if not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
        
    obj_path = os.path.join(out_dir, f"{base_name}.obj")
    glb_path = os.path.join(out_dir, f"{base_name}.glb")
    
    print(f"Exporting to {obj_path}...")
    mesh.export(obj_path)
    
    print(f"Exporting embedded {glb_path}...")
    mesh.export(glb_path)
    print("Export complete.")
