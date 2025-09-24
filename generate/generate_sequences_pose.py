import os
from functools import partial
from typing import Dict
from utils.tensors import collate
import utils.fixseed  
from functools import partial

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
import numpy as np
from pdb import set_trace as st
from utils.get_model_and_data import get_model_and_data
from models.get_model import get_model

from parser.generate import parser
import utils.fixseed 
import pickle as pkl
import utils.rotation_conversions as geometry

plt.switch_backend('agg')


def generate_actions(beta, model, dataset, epoch, params, folder, num_frames=60, 
                     durationexp=False, vertstrans=True, onlygen=False,  nspa=10, inter=False, writer=None):
    """ Generate & viz samples """

    # save pose version 
    pose= True
    # visualize with joints3D
    model.outputxyz = True
   
    model.param2xyz["jointstype"] = "vertices"

    print(f"Visualization of the epoch {epoch}")

    fact = params["fact_latent"]
    # import pdb; pdb.set_trace()

    num_classes = 10 # 103
    classes = torch.arange(num_classes)

    if not onlygen:
        nspa = 1

    nats = classes

    if durationexp:
        nspa = 4
        durations = [40, 60, 80, 100]
        gendurations = torch.tensor([[dur for cl in classes] for dur in durations], dtype=int)
    else:
        gendurations = torch.tensor([num_frames for cl in classes], dtype=int)

    if not onlygen:
        # extract the real samples
        real_samples, upper_samples, mask_real, signtext, real_lengths = dataset.get_label_sample_batch(classes.numpy())
        # signtext shape torch.Size([5, 512])



        # Visualizaion of real samples
        visualization = {"x": real_samples.to(model.device),
                         "y": classes.to(model.device),
                         "mask": mask_real.to(model.device),
                         "lengths": real_lengths.to(model.device),
                         "output": real_samples.to(model.device),
                         "signtext": signtext.to(model.device)}

        reconstruction = {"x": real_samples.to(model.device),
                          "upper": upper_samples.to(model.device),
                          "y": classes.to(model.device),
                          "lengths": real_lengths.to(model.device),
                          "mask": mask_real.to(model.device),
                          "signtext": signtext.to(model.device)}

    print("Computing the samples poses..")

   
    model.eval()
    with torch.no_grad():
        if not onlygen:      #onlygen=false
            # Get xyz for the real ones
            
            visualization["output_mesh"], visualization["out_joint3d"] = model.rot2xyz(visualization["output"],
                                                        visualization["mask"],
                                                        vertstrans=vertstrans,
                                                        beta=beta)
      
            reconstruction = model(reconstruction)  # update reconstruction dicts

            noise_same_action = "random"
            noise_diff_action = "random"

            # Generate the new data
            # import pdb ;pdb.set_trace()
            generation = model.generate(classes, gendurations, nspa=nspa,
                                        noise_same_action=noise_same_action,
                                        noise_diff_action=noise_diff_action,
                                        fact=fact, sign_text=signtext)

            generation["output_mesh"] ,generation["output_joint3d"]= model.rot2xyz(generation["output"],
                                                     generation["mask"], vertstrans=vertstrans,
                                                     beta=beta)

            outxyz,outjoint3d = model.rot2xyz(reconstruction["output"],
                                   reconstruction["mask"], vertstrans=vertstrans,
                                   beta=beta)
            reconstruction["output_mesh"] = outxyz
        else:
            if inter:
                noise_same_action = "interpolate"
            else:
                noise_same_action = "random"

            noise_diff_action = "random"

            # Generate the new data
            generation = model.generate(classes, gendurations, nspa=nspa,
                                        noise_same_action=noise_same_action,
                                        noise_diff_action=noise_diff_action,
                                        fact=fact)

            generation["output_mesh"], generation["output_joint3d"] = model.rot2xyz(generation["output"],
                                                     generation["mask"], vertstrans=vertstrans,
                                                     beta=beta)
            output = generation["output_mesh"].reshape(nspa, nats, *generation["output_mesh"].shape[1:]).cpu().numpy()

    if not onlygen:
        output = np.stack([visualization["output_mesh"].cpu().numpy(),
                           generation["output_mesh"].cpu().numpy(),
                           reconstruction["output_mesh"].cpu().numpy()])
        
        if pose: 
           

            visualization["output"]= visualization["output"].permute(0, 1, 3, 2)
            generation["output"]= generation["output"].permute(0, 1, 3, 2)
            reconstruction["output"]=reconstruction["output"].permute(0, 1, 3, 2)

            output_pose = np.stack([visualization["output"].cpu().numpy(),
                           generation["output"].cpu().numpy(),
                           reconstruction["output"].cpu().numpy()])  #(3, 10, 53, 60, 6)
            
            output_dict= { "pose": output_pose}


        
    return output_dict


def main():
    parameters, folder, checkpointname, epoch = parser()
    nspa = parameters["num_samples_per_action"]

    # no dataset needed
    if parameters["mode"] in []:  
        model = get_model(parameters)
    else:
        model, datasets = get_model_and_data(parameters)
        dataset = datasets["train"]  
    
 

    print("Restore weights..")
    checkpointpath = os.path.join(folder, checkpointname)
    state_dict = torch.load(checkpointpath, map_location=parameters["device"])
    model.load_state_dict(state_dict)

    from utils.fixseed import fixseed  
    for seed in [1]:  
        fixseed(seed)
       
        onlygen = False   
        vertstrans = False
        inter = True and onlygen
        varying_beta = False
        if varying_beta:
            betas = [-2, -1, 0, 1, 2]
        else:
            betas = [0]
        for beta in betas:
            output = generate_actions(beta, model, dataset, epoch, parameters,
                                      folder, inter=inter, vertstrans=vertstrans,
                                      nspa=nspa, onlygen=onlygen
                                      )
            if varying_beta:
                filename = "generation_beta_{}.npy".format(beta)
            else:
                filename = "generation_pose_Blender_2025_10.pkl"

            filename = os.path.join(folder, filename)
            with open(filename, 'wb') as file:
                    pkl.dump(output, file)

            print("Saved at: " + filename)


if __name__ == '__main__':
    main()
