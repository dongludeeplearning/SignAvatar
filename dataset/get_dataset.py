import torch
from copy import copy

def get_dataset(name="wlasl_smplx"):
    
    from .WLASL import  WLASL_SMPLX
    return WLASL_SMPLX



# load train and test 
def get_datasets(parameters):

    name = parameters["dataset"]
    DATA = get_dataset(name)
    
    train_dataset = DATA(split="train", **parameters)
    
    test_dataset = DATA(split="test", **parameters)

    train_prompt = None
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    datasets = {"train": train_dataset,
                "test": test_dataset}
    
    # add specific parameters from the dataset loading
    train_dataset.update_parameters(parameters)
    test_dataset.update_parameters(parameters)
    

    train_sign_clip_embeds = train_dataset.get_sign_clip_embeds(prompts=train_prompt, device=device)

    datasets['train_clip_embeds'] = train_sign_clip_embeds
    datasets['test_clip_embeds'] = train_sign_clip_embeds

    return datasets
