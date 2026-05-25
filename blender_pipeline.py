import bpy
import sys
import os
import argparse

def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()

def import_obj(filepath):
    # Depending on blender 4.0+ or older, importing obj changed
    if hasattr(bpy.ops.wm, 'obj_import'):
        bpy.ops.wm.obj_import(filepath=filepath)
    else:
        bpy.ops.import_scene.obj(filepath=filepath)
    
    # Return the imported objects
    # Assuming the scene was clear, return all objects in scene
    imported_objs = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    
    if not imported_objs:
        raise ValueError("No mesh objects found after import.")
        
    if len(imported_objs) > 1:
        # Join imported objects if there are multiple parts
        bpy.ops.object.select_all(action='DESELECT')
        for obj in imported_objs:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = imported_objs[0]
        bpy.ops.object.join()
        
    obj = bpy.context.view_layer.objects.active
    obj.name = "HighPoly"
    return obj

def setup_highpoly_material(obj, texture_path):
    # Ensure there is a material
    if not obj.data.materials:
        mat = bpy.data.materials.new(name="HighPolyMaterial")
        mat.use_nodes = True
        obj.data.materials.append(mat)
    else:
        mat = obj.data.materials[0]
        if not mat.use_nodes:
            mat.use_nodes = True
            
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    
    # Find Principled BSDF
    principled = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if not principled:
        principled = nodes.new(type='ShaderNodeBsdfPrincipled')
    
    # Load texture
    tex_image = nodes.new(type='ShaderNodeTexImage')
    if os.path.exists(texture_path):
        image = bpy.data.images.load(filepath=texture_path)
        tex_image.image = image
        
    links.new(tex_image.outputs['Color'], principled.inputs['Base Color'])

def duplicate_object(obj):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.duplicate_move()
    dup = bpy.context.view_layer.objects.active
    dup.name = "LowPoly"
    return dup

def decimate(obj, ratio):
    bpy.context.view_layer.objects.active = obj
    dec_mod = obj.modifiers.new(name='Decimate', type='DECIMATE')
    dec_mod.ratio = ratio
    bpy.ops.object.modifier_apply(modifier="Decimate")

def smart_uv_project(obj, margin):
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=1.15192, island_margin=margin, area_weight=0.0) # 1.15192 rad = ~66 deg
    bpy.ops.object.mode_set(mode='OBJECT')

def shrinkwrap(obj, target):
    bpy.context.view_layer.objects.active = obj
    sw_mod = obj.modifiers.new(name='Shrinkwrap', type='SHRINKWRAP')
    sw_mod.target = target
    sw_mod.wrap_method = 'NEAREST_SURFACEPOINT'
    bpy.ops.object.modifier_apply(modifier="Shrinkwrap")

def setup_baking(low_poly, diffuse_path, normal_path, tex_size):
    # Setup rendering engine
    bpy.context.scene.render.engine = 'CYCLES'
    bpy.context.scene.cycles.device = 'CPU'
    bpy.context.scene.cycles.bake_type = 'DIFFUSE'
    # Setup selected to active properties
    bpy.context.scene.render.bake.use_selected_to_active = True
    bpy.context.scene.render.bake.cage_extrusion = 0.05
    bpy.context.scene.render.bake.use_clear = True
    
    # Material for LowPoly to receive baking
    mat = bpy.data.materials.new(name="LowPolyMaterial")
    mat.use_nodes = True
    # Remove existing materials and add the new one
    low_poly.data.materials.clear()
    low_poly.data.materials.append(mat)
    
    nodes = mat.node_tree.nodes
    
    # Diffuse Node target
    diffuse_node = nodes.new(type='ShaderNodeTexImage')
    diffuse_node.name = "DiffuseBakeNode"
    diffuse_img = bpy.data.images.new("BakedDiffuse", width=tex_size, height=tex_size)
    diffuse_img.filepath_raw = diffuse_path
    diffuse_img.file_format = 'PNG'
    diffuse_node.image = diffuse_img
    
    # Normal Node target
    normal_node = nodes.new(type='ShaderNodeTexImage')
    normal_node.name = "NormalBakeNode"
    normal_img = bpy.data.images.new("BakedNormal", width=tex_size, height=tex_size)
    normal_img.filepath_raw = normal_path
    normal_img.file_format = 'PNG'
    normal_img.colorspace_settings.name = 'Non-Color'
    normal_node.image = normal_img
    
    return diffuse_node, normal_node, diffuse_img, normal_img

def main():
    # Pass arguments after "--"
    if "--" not in sys.argv:
        print("Required arguments not provided. Use: blender -b -P script.py -- --source <file>")
        return
    
    argv = sys.argv[sys.argv.index("--") + 1:]
    
    parser = argparse.ArgumentParser(description="Blender pipeline")
    parser.add_argument("--source", required=True)
    parser.add_argument("--texture", required=False)
    parser.add_argument("--ratio", type=float, default=0.1)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--tex_size", type=int, default=1024)
    args = parser.parse_args(argv)
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    clear_scene()
    
    print(f"Importing {args.source}...")
    high_poly = import_obj(args.source)
    
    if args.texture and os.path.exists(args.texture):
        setup_highpoly_material(high_poly, args.texture)
        
    print("Duplicating object...")
    low_poly = duplicate_object(high_poly)
    
    print(f"Decimating object to {args.ratio}...")
    decimate(low_poly, args.ratio)
    
    print("Smart UV Project...")
    smart_uv_project(low_poly, margin=0.02)
    
    print("Shrinkwrapping...")
    shrinkwrap(low_poly, high_poly)
    
    diffuse_path = os.path.join(args.out_dir, "baked_diffuse.png")
    normal_path = os.path.join(args.out_dir, "baked_normal.png")
    
    diff_node, norm_node, diff_img, norm_img = setup_baking(low_poly, diffuse_path, normal_path, args.tex_size)
    
    bpy.ops.object.select_all(action='DESELECT')
    high_poly.select_set(True)
    low_poly.select_set(True)
    bpy.context.view_layer.objects.active = low_poly
    
    mat = low_poly.data.materials[0]
    
    print("Baking Diffuse...")
    # Blender 3/4 context options for diffuse bake
    # Disable direct and indirect contribution so it's just pure color "Color"
    bpy.context.scene.cycles.bake_type = 'DIFFUSE'
    bpy.context.scene.render.bake.use_pass_direct = False
    bpy.context.scene.render.bake.use_pass_indirect = False
    bpy.context.scene.render.bake.use_pass_color = True
    
    mat.node_tree.nodes.active = diff_node
    # Actually perform the bake
    bpy.ops.object.bake(type='DIFFUSE')
    diff_img.save()
    print(f"Saved {diffuse_path}")

    # For bake normal, the selected to active handles the high-poly surface transfer
    print("Baking Normal...")
    bpy.context.scene.cycles.bake_type = 'NORMAL'
    mat.node_tree.nodes.active = norm_node
    bpy.ops.object.bake(type='NORMAL')
    norm_img.save()
    print(f"Saved {normal_path}")
    
    # Export
    print("Exporting GLB...")
    # We must only export the low poly object
    bpy.ops.object.select_all(action='DESELECT')
    low_poly.select_set(True)
    
    # Setup PBR node correctly for GLB export
    # The normal map must go through a Normal Map node
    principled = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if principled:
        mat.node_tree.links.new(diff_node.outputs['Color'], principled.inputs['Base Color'])
        
        normal_map_node = mat.node_tree.nodes.new(type='ShaderNodeNormalMap')
        mat.node_tree.links.new(norm_node.outputs['Color'], normal_map_node.inputs['Color'])
        mat.node_tree.links.new(normal_map_node.outputs['Normal'], principled.inputs['Normal'])
        
        # Set metallic/roughness to avoid full black display
        if 'Metallic' in principled.inputs:
            principled.inputs['Metallic'].default_value = 0.0
        if 'Roughness' in principled.inputs:
            principled.inputs['Roughness'].default_value = 0.8
            
    export_path = os.path.join(args.out_dir, "optimized.glb")
    # Using glTF exporter
    if hasattr(bpy.ops.export_scene, 'gltf'):
        bpy.ops.export_scene.gltf(
            filepath=export_path,
            export_format='GLB',
            use_selection=True,
            export_normals=True,
            export_materials='EXPORT',
            export_yup=True
        )
    else:
        print("GLTF Export not available")

if __name__ == "__main__":
    main()
