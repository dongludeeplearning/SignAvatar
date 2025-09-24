import os
import torch
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

from train.trainer import train, test
from utils.tensors import collate
from utils.get_model_and_data import get_model_and_data

from parser.recognition import training_parser
import utils.fixseed  # noqa
from train.trainer import train
from utils.tensors import collate
import utils.fixseed  # noqa
from functools import partial
from pdb import set_trace as st

def do_epochs(model, datasets, parameters, optimizer, writer):
    train_dataset = datasets["train"]
    train_sign_clip = datasets['train_clip_embeds']
    train_collate_fn = partial(collate, lang_embed_dict=train_sign_clip)

    train_iterator = DataLoader(train_dataset, batch_size=parameters["batch_size"],
                                shuffle=True, num_workers=8, collate_fn=train_collate_fn)

    if "test" in datasets:
        test_dataset = datasets["test"]
        test_iterator = DataLoader(test_dataset, batch_size=parameters["batch_size"],
                                   shuffle=False, num_workers=8, collate_fn=collate)

    for epoch in range(1, parameters["num_epochs"]+1):
        train_dict_loss = train(model, optimizer, train_iterator, model.device,0)
        if "test" in datasets:
            test_dict_loss = test(model, optimizer, test_iterator, model.device,0)
        
        for key in train_dict_loss.keys():
            train_dict_loss[key] /= len(train_iterator)
            if "test" in datasets:
                test_dict_loss[key] /= len(test_iterator)
            writer.add_scalar(f"Loss/{key}", train_dict_loss[key], epoch)
            if "test" in datasets:
                writer.add_scalar(f"TestLoss/{key}", test_dict_loss[key], epoch)

        if "test" in datasets:
            print(f"Epoch {epoch}, train losses: {train_dict_loss}, test_loses: {test_dict_loss}")
        else:
            print(f"Epoch {epoch}, train losses: {train_dict_loss}")

        if ((epoch % parameters["snapshot"]) == 0) or (epoch == parameters["num_epochs"]):
            checkpoint_path = os.path.join(parameters["folder"],
                                           'checkpoint_{:04d}.pth.tar'.format(epoch))
            print('Saving checkpoint {}'.format(checkpoint_path))
            torch.save(model.state_dict(), checkpoint_path)

        writer.flush()


def main():    
    # parse options
    parameters = training_parser()
    
    # logging tensorboard
    writer = SummaryWriter(log_dir=parameters["folder"])

    model, datasets = get_model_and_data(parameters)
    datasets.pop("test")
    print('already pop test!')

    # optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=parameters["lr"])

    print('Total params: %.2fM' % (sum(p.numel() for p in model.parameters()) / 1000000.0))
    print("Training model..")
    do_epochs(model, datasets, parameters, optimizer, writer)

    writer.close()


if __name__ == '__main__':
    main()
