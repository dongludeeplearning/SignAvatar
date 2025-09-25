'''
This code is used to render images with Blender Script.
Author : Lu Dong
Date : 2024-04-10 
Copyright (c) 2024 by Lu Dong <ludong@buffalo.edu>, All Rights Reserved.
'''

import os 
import bpy
import math
from mathutils import Matrix, Vector, Euler


# render img from smplx models
class Condition:
    def __init__(self, head="", tail="", interven="", multail=None):
        self.head = head.lower()
        self.tail = tail.lower()
        self.interven = interven.lower()
        self.multail = [x.lower() for x in (multail if multail is not None else [])]


# Get list of all files (including files in sub-dir) given one path and searching conditions
def search_files_with_condition(cond, path):
    file_list = []

    for root, _, files in os.walk(path):
        for file in files:
            tmp = file.lower()
            if (tmp.startswith(cond.head) and 
                (tmp.endswith(cond.tail) or any(tmp.endswith(tail) for tail in cond.multail)) and 
                cond.interven in tmp):
                file_list.append(os.path.join(root, file))

    return sorted(file_list)

def render_img(smplx_pose_data, output_path, gender=False):
    """Render image from a given pose and save to output path."""
    
    # loading pose
    bpy.ops.object.editmode_toggle()
    bpy.ops.object.editmode_toggle()
    bpy.ops.object.smplx_update_joint_locations()
    bpy.ops.object.smplx_set_poseshapes()
    bpy.ops.object.smplx_load_pose(filepath=smplx_pose_data)
    
    # reset facial expression
    bpy.ops.object.smplx_reset_expression_shape()
    
    # save rendering img
    bpy.context.scene.render.image_settings.file_format="PNG"
    bpy.context.scene.render.filepath = output_path
    bpy.ops.render.render(use_viewport=True, write_still=True)


def setup_environment_and_model(gender_flag):
    """Setup the environment (camera, light) and load SMPLx model."""
    c_degree_x = 80
    c_degree_y = 359.66
    c_degree_z = -2.3592
    c_radian_x = math.radians(c_degree_x)
    c_radian_y = math.radians(c_degree_y)
    c_radian_z = math.radians(c_degree_z)
    l_degree_x = 37
    l_degree_y = 3
    l_degree_z = 106
    l_radian_x = math.radians(l_degree_x)
    l_radian_y = math.radians(l_degree_y)
    l_radian_z = math.radians(l_degree_z)
   
    bpy.data.objects["Camera"].location = Vector((-0.10728, -2.166, 0.39121))#
    bpy.data.objects["Light"].location = Vector((-0.070103, -1.2843, 0.37593))
    bpy.data.objects["Camera"].rotation_euler = Euler((c_radian_x,c_radian_y,c_radian_z), 'XYZ')
    bpy.data.objects["Light"].rotation_euler = Euler((l_radian_x, l_radian_y , l_radian_z), 'XYZ')

    #set light
    light_obj = bpy.data.objects["Light"]
    if light_obj.data.type == 'POINT':
        light_obj.data.energy = 1000
        light_obj.data.diffuse_factor = 1.0
        light_obj.data.specular_factor = 1.0
        light_obj.data.volume_factor = 1.0
        light_obj.data.shadow_soft_size = 2.47
    else:
        print("Light object is not a point light!")
    # Set the background to white color
    bpy.context.scene.world.use_nodes = True
    bg = bpy.context.scene.world.node_tree.nodes['Background']
    bg.inputs[0].default_value = (0.05, 0.05, 0.05, 1)  # RGBA for white
    bg.inputs[1].default_value = 1.0  # Strength
    # focus:
    bpy.data.cameras["Camera"].lens = 100 
    # resolution
    bpy.context.scene.render.resolution_x = 1000 # set  width
    bpy.context.scene.render.resolution_y = 1000  # set height

    
    
    # load smplx model
    if gender_flag:
        model_name = "SMPLX-male"
        mesh_name = "SMPLX-mesh-male"
        bpy.data.window_managers["WinMan"].smplx_tool.smplx_gender = 'male'
        bpy.data.window_managers["WinMan"].smplx_tool.smplx_texture = 'smplx_texture_m_alb.png'
    else:
        model_name = "SMPLX-female"
        mesh_name = "SMPLX-mesh-female"
        bpy.data.window_managers["WinMan"].smplx_tool.smplx_gender = 'female'
        bpy.data.window_managers["WinMan"].smplx_tool.smplx_texture = 'smplx_texture_f_alb.png'        
    bpy.ops.scene.smplx_add_gender()        
    bpy.ops.object.smplx_set_texture()

def clean_up_model(model_name, mesh_name):
    """Clean up the loaded SMPLx model after rendering."""
    
    # remove the smplx-model and its mesh
    delete_target = bpy.data.objects[model_name]
    bpy.data.objects.remove(delete_target)
    delete_target = bpy.data.objects[mesh_name]
    bpy.data.objects.remove(delete_target)

    


def main():
    # Set up input and output directories
    in_dir = os.path.abspath(r"/Work/SignAvatar/blender_app/data/format")  # change to your own Path
    out_dir = os.path.abspath(r"/Work/SignAvatar/blender_app/data/rendered")
    os.makedirs(out_dir, exist_ok=True)

    # Set gender flag and setup environment
    gender_flag = False
    setup_environment_and_model(gender_flag)

    # Fetch list of files to process
    cond = Condition(tail=".pkl")
    file_list = search_files_with_condition(cond, in_dir)

    # Process each file and render output
    for file_path in file_list:
        output_path = file_path.replace(in_dir, out_dir).replace(".pkl", ".png")
        output_subdir = os.path.dirname(output_path)
        os.makedirs(output_subdir, exist_ok=True)
        
        render_img(file_path, output_path, gender=gender_flag)
        print("Rendered to:", output_path)

    # Cleanup after rendering
    model_name = "SMPLX-male" if gender_flag else "SMPLX-female"
    mesh_name = "SMPLX-mesh-male" if gender_flag else "SMPLX-mesh-female"
    clean_up_model(model_name, mesh_name)
                    
    

if __name__ == "__main__":
    main()
 