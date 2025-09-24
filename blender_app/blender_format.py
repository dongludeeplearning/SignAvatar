'''
This code is used to change the generated PKL file to seperate blender format;
Author : Lu Dong
Date : 2023-11-20
Copyright (c) 2023 by Lu Dong <ludong@buffalo.edu>, All Rights Reserved
'''
import numpy as np
import sys
import os
import torch
import pickle
import json

from utils.rotation_conversions import rotation_6d_to_matrix, matrix_to_axis_angle    
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))                                                                                                              


covert_name_dict = {"root_pose": "global_orient",
                    "body_pose": "body_pose",
                    "lhand_pose": "left_hand_pose",
                    "rhand_pose": "right_hand_pose",
                    "jaw_pose": "jaw_pose"
                    }



def load_h4w_data(file_path):
    with open(file_path, "r") as loader:
        h4w_dict = json.load(loader)

    return h4w_dict


def h4w2agora(h4wdata):
    # convert h4w data to agora format:
    h4w2agora_dict = {}
    h4w2agora_dict["betas"] = np.zeros((1, 10))
    h4w2agora_dict["expression"] = np.zeros((1, 10))
    h4w2agora_dict["jaw_pose"] = np.zeros((1, 3))
    h4w2agora_dict["gender"] = "NEUTRAL"
    for key in sorted(h4wdata.keys()):
        tmp_data = np.array(h4wdata[key]).reshape(1, -1)

        if key in covert_name_dict.keys():
            new_key = covert_name_dict[key]
            h4w2agora_dict[new_key] = tmp_data
            print(tmp_data.shape)
        else:
            continue


    return h4w2agora_dict


# input pose is 53 x duration x 3
def pkl_h4w2agora(pose_data):
    agora_dict = {}

    agora_dict["global_orient"] = pose_data[0, :]
    agora_dict["body_pose"] = pose_data[1:22, :]
    agora_dict["left_hand_pose"] = pose_data[22:37, :]
    agora_dict["right_hand_pose"] = pose_data[37:52, :]
    agora_dict["jaw_pose"] = pose_data[52, :]

    for key, value in agora_dict:
        #.reshape(1, -1)
        tmp_value = torch.from_numpy(value)
        #aa_value = bat
    return agora_dict


def main():

    pkl_path = 'checkpoints/train_cvae_upper_01192024/generation_pose_Blender_2025_10.pkl'
    with open(pkl_path, "rb") as loader:
        h4w_data = pickle.load(loader)
    dataset_num, label_num, pose_nums, duration, dim = h4w_data["pose"].shape

    out_dir = 'blender_app/data_format/'
    os.makedirs(out_dir, exist_ok=True)

    dataset_map = {0: "gt", 1: "gen", 2: "recons"}
    for map_ind in range(dataset_num):
        print(f"Running on {dataset_map[map_ind]}set now...")
        for label_ind in range(label_num):
            pose_clip = np.transpose(h4w_data["pose"][map_ind, label_ind, :], (1, 0, 2))
            d, j, f_dim = pose_clip.shape
   

            # create outsubdir
            out_subdir = f"{out_dir}/{dataset_map[map_ind]}/{label_ind}/"
            os.makedirs(out_subdir, exist_ok=True)
            # run for each "frame"
            for t_ind in range(duration):
                pose_6d = pose_clip[t_ind, :]
                pose_6d = torch.from_numpy(pose_6d)

                # 6d to rot_matrix
                pose_rot_mat = rotation_6d_to_matrix(pose_6d)
                pose_aa = matrix_to_axis_angle(pose_rot_mat)
                # backt to numpy
                pose_aa = pose_aa.numpy()

                tmp_pose_aa = pose_aa 
                tmp_agora_dict = {}

                tmp_agora_dict["global_orient"] = np.zeros((1, 3)) 
                tmp_agora_dict["body_pose"] = tmp_pose_aa[1:22, :].reshape(1, -1)
                tmp_agora_dict["left_hand_pose"] = tmp_pose_aa[22:37, :].reshape(1, -1)
                tmp_agora_dict["right_hand_pose"] = tmp_pose_aa[37:52, :].reshape(1, -1)
                tmp_agora_dict["jaw_pose"] = tmp_pose_aa[52, :].reshape(1, -1)
                tmp_agora_dict["betas"] = np.zeros((1, 10))
                tmp_agora_dict["expression"] = np.zeros((1, 10))
                tmp_agora_dict["gender"] = "NEUTRAL"


                output_path = f"{out_subdir}/{t_ind:03d}.pkl"
                with open(output_path, "wb") as dumper:
                    pickle.dump(tmp_agora_dict, dumper)


if __name__ == '__main__':
    main()