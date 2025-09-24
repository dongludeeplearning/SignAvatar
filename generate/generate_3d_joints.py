import os
from functools import partial
from typing import Dict
from src.utils.tensors import collate
import src.utils.fixseed  # noqa
from functools import partial

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
import numpy as np

from src.utils.get_model_and_data import get_model_and_data
from src.models.get_model import get_model

from src.parser.generate import parser
import src.utils.fixseed  # noqa


plt.switch_backend('agg')


def generate_actions(beta, model, dataset, epoch, params, folder, num_frames=60, 
                     durationexp=False, vertstrans=True, onlygen=False, nspa=10, inter=False, writer=None):
    """ Generate & viz samples """

    # visualize with joints3D
    model.outputxyz = True
    # print("remove smpl")
    model.param2xyz["jointstype"] = "vertices"

    print(f"Visualization of the epoch {epoch}")

    fact = params["fact_latent"]
    # import pdb; pdb.set_trace()
    # num_classes = dataset.num_classes

    num_classes = 5
    classes = torch.arange(num_classes)
    # classes =torch.tensor([ 476 ])
  

    # signtext = []
    # for cls in classes:
    #     signtext.append(lang_embed_dict[dataset._action_classes[cls.item()]][0])
    # signtext = torch.cat(signtext, dim=0).float()

    if not onlygen:
        nspa = 1

    nats = num_classes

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

    # generate the repr (joints3D/pose etc)
    model.eval()
    with torch.no_grad():
        if not onlygen:      #onlygen=false
            # Get xyz for the real ones
            visualization["output_mesh"], visualization["output_joint3d"] = model.rot2xyz(visualization["output"],
                                                        visualization["mask"],
                                                        vertstrans=vertstrans,
                                                        beta=beta)
            #dict_keys(['x', 'upper', 'y', 'lengths', 'mask', 'signtext', 'x_mesh', 'x_joint3d', 'mask_en', 'mu', 'logvar', 'z', 'output', 'output_mesh', 'output_joint3d'])
            # Reconstruction of the real data
            reconstruction = model(reconstruction)  # update reconstruction dicts

            noise_same_action = "random"
            noise_diff_action = "random"

            # Generate the new data
            import pdb ;pdb.set_trace()
            generation = model.generate(classes, gendurations, nspa=nspa,
                                        noise_same_action=noise_same_action,
                                        noise_diff_action=noise_diff_action,
                                        fact=fact, sign_text=signtext)

            generation["output_mesh"] ,generation["output_joint3d"] = model.rot2xyz(generation["output"],
                                                     generation["mask"], vertstrans=vertstrans,
                                                     beta=beta)

            outxyz,outjoint3d = model.rot2xyz(reconstruction["output"],
                                   reconstruction["mask"], vertstrans=vertstrans,
                                   beta=beta)
            reconstruction["output_mesh"] = outxyz
            reconstruction["output_joint3d"]=outjoint3d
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
        output = np.stack([visualization["output_joint3d"][:,:55,:,:].cpu().numpy(),
                           generation["output_joint3d"][:,:55,:,:].cpu().numpy(),
                           reconstruction["output_joint3d"][:,:55,:,:].cpu().numpy()])

    return output


def main():
    parameters, folder, checkpointname, epoch = parser()
    nspa = parameters["num_samples_per_action"]

    # no dataset needed
    if parameters["mode"] in []:   # ["gen", "duration", "interpolate"]:
        model = get_model(parameters)
    else:
        model, datasets = get_model_and_data(parameters)
        dataset = datasets["train"]  # same for ntu



    print("Restore weights..")
    checkpointpath = os.path.join(folder, checkpointname)
    state_dict = torch.load(checkpointpath, map_location=parameters["device"])
    model.load_state_dict(state_dict)

    from utils.fixseed import fixseed  # noqa
    for seed in [1]:  # [0, 1, 2]:
        fixseed(seed)
        # visualize_params
        onlygen = False   ##### change to generate 3 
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
                filename = "generation_0516_apple_joint3d.npy"

            filename = os.path.join(folder, filename)
            np.save(filename, output)
            print("Saved at: " + filename)


if __name__ == '__main__':
    main()
