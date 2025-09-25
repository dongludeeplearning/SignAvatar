import torch
import utils.rotation_conversions as geometry

from .smpl import  SMPLX
from .get_model import JOINTSTYPES
from pdb import set_trace as st 


class Rotation2vertices:    
    def __init__(self, device):
        self.device = device
        self.smplx_model = SMPLX().eval().to(device)  

    def __call__(self, x, mask, pose_rep, translation, glob,
                 jointstype, vertstrans, betas=None, beta=0,
                 glob_rot=None, **kwargs):                            
        if pose_rep == "xyz":  
            return x    
     
        if mask is None:
            mask = torch.ones((x.shape[0], x.shape[-1]), dtype=bool, device=x.device)

        if not glob and glob_rot is None:
            raise TypeError("You must specify global rotation if glob is False")

        if jointstype not in JOINTSTYPES:
            raise NotImplementedError("This jointstype is not implemented.")
        
        if translation:
            x_translations = x[:, -1, :3]
            x_rotations = x[:, :-1]  #
        else:
            x_rotations = x
        
       
        x_rotations = x_rotations.permute(0, 3, 1, 2)
        nsamples, time, njoints, feats = x_rotations.shape

        if pose_rep == "rotvec":
            rotations = geometry.axis_angle_to_matrix(x_rotations[mask])
        elif pose_rep == "rotmat":
            rotations = x_rotations[mask].view(-1, njoints, 3, 3)
        elif pose_rep == "rotquat":
            rotations = geometry.quaternion_to_matrix(x_rotations[mask])
        elif pose_rep == "rot6d":
            rotations = geometry.rotation_6d_to_matrix(x_rotations[mask])   
        elif pose_rep == "smplx3d" or "smplx6d":    
            rotations= geometry.rotation_6d_to_matrix(x_rotations[mask]) 
        else:
            raise NotImplementedError("No geometry for this one.")

       
        if not glob:
            global_orient = torch.tensor(glob_rot, device=x.device)
            global_orient = geometry.axis_angle_to_matrix(global_orient).view(1, 1, 3, 3)
            global_orient = global_orient.repeat(len(rotations), 1, 1, 1)
        else:
            global_orient = rotations[:, 0] 
            rotations = rotations[:, 1:]   

        if betas is None:
            betas = torch.zeros([rotations.shape[0], self.smplx_model.num_betas],
                                dtype=rotations.dtype, device=rotations.device)
            betas[:, 1] = beta    

       
      
        root_pose=global_orient.unsqueeze(1) 
        body_pose=rotations[:,:21]  
        lhand_pose=rotations[:,21:36] 
        rhand_pose=rotations[:,36:51] 
        jaw_pose=rotations[:,51].unsqueeze(1) 
    
        out = self.smplx_model(betas=betas, global_orient=root_pose, body_pose=body_pose,left_hand_pose=lhand_pose,right_hand_pose=rhand_pose,jaw_pose=jaw_pose)  
       
        joints_vertices= out["vertices"]  
        joints_3d= out["joints"]   


        vertices_only= False
        if vertices_only:
            x_xyz = torch.empty(nsamples, time, joints_vertices.shape[1], 3, device=x.device, dtype=x.dtype)  
            x_xyz[~mask] = 0
            x_xyz[mask] = joints_vertices
            x_xyz = x_xyz.permute(0, 2, 3, 1).contiguous()

            if jointstype != "vertices":
                rootindex = JOINTSTYPE_ROOT[jointstype]
                x_xyz = x_xyz - x_xyz[:, [rootindex], :, :]

            if translation and vertstrans:                
                x_translations = x_translations - x_translations[:, :, [0]]
                x_xyz = x_xyz + x_translations[:, None, :, :]

            return x_xyz            

        else: 
            x_mesh = torch.empty(nsamples, time, joints_vertices.shape[1], 3, device=x.device, dtype=x.dtype)  
            x_mesh[~mask] = 0
            x_mesh[mask] = joints_vertices
            x_mesh = x_mesh.permute(0, 2, 3, 1).contiguous() 
            
            x_joint3d = torch.empty(nsamples, time, joints_3d.shape[1], 3, device=x.device, dtype=x.dtype) 
            x_joint3d[~mask] = 0
            x_joint3d[mask] = joints_3d
            x_joint3d = x_joint3d.permute(0, 2, 3, 1).contiguous()

            if translation and vertstrans:  
                x_translations = x_translations - x_translations[:, :, [0]]
                x_mesh = x_mesh + x_translations[:, None, :, :]
                x_joint3d= x_joint3d + x_translations[:, None, :, :]

            return x_mesh, x_joint3d