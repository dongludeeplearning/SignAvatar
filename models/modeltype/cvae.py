import torch
from .cae import CAE
import random
import clip
from pdb import set_trace as st 

class CVAE(CAE):
    def reparameterize(self, batch, seed=None):
        mu, logvar = batch["mu"], batch["logvar"]
        std = torch.exp(logvar / 2)

        if seed is None:
            eps = std.data.new(std.size()).normal_()
        else:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)
            eps = std.data.new(std.size()).normal_(generator=generator)

        z = eps.mul(std).add_(mu)
        return z    


    def forward(self, batch, epoch=None):       
        
        if epoch is not None:
            if epoch < 501:
                mask_ratio= 0
            elif 500< epoch < 1001:
                mask_ratio= 0.1
            elif 1000 < epoch < 1501:
                mask_ratio=0.2
            elif 1500< epoch < 2001:
                mask_ratio=0.3
            elif 2000 < epoch < 2501:
                mask_ratio=0.4
            elif 2500 < epoch < 3001:
                 mask_ratio=0.5
            else :
                mask_ratio=0.6
        else:
            mask_ratio= 0  # for evaluation

        # mask_ratio= 0  # only for ablation study

        
        if self.outputxyz:  # use vertices , then compute smplx vertices 
            batch["x_mesh"], batch["x_joint3d"] = self.rot2xyz(batch["x"], batch["mask"])   # batch(x) size is torch.Size([20, 53, 6, 60])
        elif self.pose_rep == "xyz":
            batch["x_xyz"] = batch["x"]


        #set maske ratio
        seq= batch['upper'].permute(3,1,2,0)
        nframes, njoints, nfeats, bs=seq.shape
        batch['mask_en']=batch['mask']
   
        
        if mask_ratio > 0.0: 
            selected_indices= random.sample(
                list(range(0, nframes)), int((1-mask_ratio)*(nframes))
            )
            selected_indices=set(selected_indices)
            selected_indices = sorted(list(selected_indices))
            batch['upper']=seq[selected_indices].permute(3,1,2,0) # random  mask some ratio
            batch['mask_en']=batch['mask'].permute(1,0)[selected_indices].permute(1,0)  # give a matched mask
        
        # encode
        batch.update(self.encoder(batch))
        batch["z"] = self.reparameterize(batch)
        
        # decode
        batch.update(self.decoder(batch))
        
        # if we want to output xyz
        if self.outputxyz:
            batch["output_mesh"],batch["output_joint3d"] = self.rot2xyz(batch["output"], batch["mask"])
        elif self.pose_rep == "xyz":
            batch["output_xyz"] = batch["output"]
   
        return batch

    def return_latent(self, batch, seed=None):
        distrib_param = self.encoder(batch)
        batch.update(distrib_param)
        return self.reparameterize(batch, seed=seed)
