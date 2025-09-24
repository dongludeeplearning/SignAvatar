import os
import torch
from torch.utils.tensorboard import SummaryWriter

from torch.utils.data import DataLoader
from train.trainer import train
from utils.tensors import collate
import utils.fixseed  # noqa
from functools import partial

from parser.training import parser
from utils.get_model_and_data import get_model_and_data
from pdb import set_trace as st

def do_epochs(model, datasets, parameters, optimizer, writer, resume=0):
    dataset = datasets['train']
    train_sign_clip = datasets['train_clip_embeds']
   

    train_collate_fn = partial(collate, lang_embed_dict=train_sign_clip)

    train_iterator = DataLoader(dataset, batch_size=parameters["batch_size"],
                                    shuffle=True, num_workers=8, collate_fn=train_collate_fn)


    logpath = os.path.join(parameters["folder"], "training.log")
    with open(logpath, "w") as logfile:
        for epoch in range(resume, parameters["num_epochs"]+1):
            # train the model 
            
            dict_loss = train(model, optimizer, train_iterator, model.device, epoch)

            for key in dict_loss.keys():
                dict_loss[key] /= len(train_iterator)
                writer.add_scalar(f"Loss/{key}", dict_loss[key], epoch)

            epochlog = f"Epoch {epoch}, train losses: {dict_loss}"
            print(epochlog)
            print(epochlog, file=logfile)

            if ((epoch % parameters["snapshot"]) == 0) or (epoch == parameters["num_epochs"]):
                checkpoint_path = os.path.join(parameters["folder"],
                                               'checkpoint_{:04d}.pth.tar'.format(epoch))
                print('Saving checkpoint {}'.format(checkpoint_path))
                torch.save(model.state_dict(), checkpoint_path)

            writer.flush()


if __name__ == '__main__':
    # parse options
    parameters = parser()
    writer = SummaryWriter(log_dir=parameters["folder"])

    model, datasets = get_model_and_data(parameters)
 
    resume =False
    if resume:
        print("Restore weights..")
        folder="exps/train_cvae_upper_0508"
        checkpointname='checkpoint_1600.pth.tar'
        epoch_name=checkpointname.split(".")[0].split("_")[1]
        print("Restore eposh", int(epoch_name))
        
        checkpointpath = os.path.join(folder, checkpointname)
        state_dict = torch.load(checkpointpath, map_location=parameters["device"])
        model.load_state_dict(state_dict)
        ep_start=int(epoch_name)
    else:
        ep_start=0

    # optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=parameters["lr"])

    print('Total params: %.2fM' % (sum(p.numel() for p in model.parameters()) / 1000000.0))
    print("Training model..")

    do_epochs(model, datasets, parameters, optimizer, writer, ep_start)
  

    writer.close()
