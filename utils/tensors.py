import torch
from typing import Optional, Dict
import pdb
import random


def lengths_to_mask(lengths):
    max_len = max(lengths)
    mask = torch.arange(max_len, device=lengths.device).expand(len(lengths), max_len) < lengths.unsqueeze(1)
    return mask
    

def collate_tensors(batch):
    dims = batch[0].dim()
    max_size = [max([b.size(i) for b in batch]) for i in range(dims)]
    size = (len(batch),) + tuple(max_size)
    canvas = batch[0].new_zeros(size=size)
    for i, b in enumerate(batch):
        sub_tensor = canvas[i]
        for d in range(dims):
            sub_tensor = sub_tensor.narrow(d, 0, b.size(d))
        sub_tensor.add_(b)
    return canvas


def collate(batch,lang_embed_dict: Optional[Dict] = None):
    
    databatch = [b[0] for b in batch]
    labelbatch = [b[1] for b in batch]
    # signbatch= [b[2] for b in batch]  # text 

   
    if lang_embed_dict is not None:
        signclip = []
        for b in batch:
            # lang_embed = random.choice(lang_embed_dict[b[2]])  # b[2] : text
            lang_embed = lang_embed_dict[b[2]][0] # b[2] : text
          
            signclip.append(lang_embed)
        signclip = torch.cat(signclip, dim=0).float()
    else:
        signclip = None


    lenbatch = [len(b[0][0][0]) for b in batch]
    databatchTensor = collate_tensors(databatch) 
    labelbatchTensor = torch.as_tensor(labelbatch)
    lenbatchTensor = torch.as_tensor(lenbatch)


    # #0,1,4,7,10, 14,15, [17-53)  = 43
    # upper_indices= [0, 1, 4, 7, 10, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 16, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
    #                 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52]  #len=43
    
    #selectd upper dim=44
    upper_indices= [0, 3, 6, 9,
                    12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
                    37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 ]  

    
    seq=databatchTensor.permute(1,0,2,3)
    upperbatch=seq[upper_indices].permute(1,0,2,3)

    maskbatchTensor = lengths_to_mask(lenbatchTensor)
    
    batch = {"x": databatchTensor, 
            "upper":upperbatch, 
            "y": labelbatchTensor,
            "signtext":  signclip,
            "mask": maskbatchTensor, 
            "lengths": lenbatchTensor}
    return batch
