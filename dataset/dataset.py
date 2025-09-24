import random

import numpy as np
import torch
from utils.tensors import collate
from utils.misc import to_torch
import utils.rotation_conversions as geometry
from typing import Optional, List, Dict
import clip 
from tqdm import tqdm
from pdb import set_trace as st

POSE_REPS = ["xyz", "rotvec", "rotmat", "rotquat", "rot6d", "smplx6d", "smplx3d"]


class Dataset(torch.utils.data.Dataset):
    def __init__(self, num_frames=1, sampling="conseq", sampling_step=1, split="train",
                 pose_rep="rot6d", translation=False, glob=True, max_len=-1, min_len=-1, num_seq_max=-1, **kwargs):
        self.num_frames = num_frames
        self.sampling = sampling
        self.sampling_step = sampling_step
        self.split = split
        self.pose_rep = pose_rep
        self.translation = False  # make it false for new dataset version 
        self.glob = glob
        self.max_len = max_len
        self.min_len = min_len
        self.num_seq_max = num_seq_max

        if self.split not in ["train", "dev", "test"]:
            raise ValueError(f"{self.split} is not a valid split")

        super().__init__()

        # to remove shuffling
        self._original_train = None
        self._original_test = None


    def action_to_label(self, action):          
        return self._action_to_label[action]

    def label_to_action(self, label):
        import numbers
        if isinstance(label, numbers.Integral):
            return self._label_to_action[str(label)]  # change to char
        else:  # if it is one hot vector
            label = np.argmax(label)
            return self._label_to_action[label]

    def get_pose_data(self, data_index, frame_ix):
        pose = self._load(data_index, frame_ix)
        label = self.get_label(data_index)
        return pose, label  # torch.Size([54, 6, 60])

    def get_label(self, ind):
        action = self.get_action(ind)
        return self.action_to_label(action)

    def get_action(self, ind):
        return self._actions[ind]

    def action_to_action_name(self, action):
        return self._action_classes[action]

    def label_to_action_name(self, label):
        action = self.label_to_action(label)
        return self.action_to_action_name(action)

    def __getitem__(self, index):
        # retrieve a sample from the dataset
        if self.split == 'train':
            data_index = self._train[index]
        else:
            data_index = self._test[index]

        inp, target, classname = self._get_item_data_index(data_index)
        return inp, target , classname   # torch.Size([54, 6, 60]), 1

    def _load(self, ind, frame_ix):
        ## load pose data
        pose_rep = self.pose_rep   # rot6d
        
        if pose_rep != "smplx3d" : # no need translation
            if pose_rep == "xyz" or self.translation:    # if translation get ret_tr   here, joints3D is regressed from vertices
                if getattr(self, "_load_joints3D", None) is not None:
                    # Locate the root joint of initial pose at origin
                    joints3D = self._load_joints3D(ind, frame_ix)
                    joints3D = joints3D - joints3D[0, 0, :]
                    ret = to_torch(joints3D)     #torch.Size([60, 18, 3])  // torch.Size([60, 144, 3])
                    if self.translation:
                        ret_tr = ret[:, 0, :]   # torch.Size([60, 3]) // torch.Size([60, 3])
                else:
                    if pose_rep == "xyz":
                        raise ValueError("This representation is not possible.")
                    if getattr(self, "_load_translation") is None:
                        raise ValueError("Can't extract translations.")
                    ret_tr = self._load_translation(ind, frame_ix)
                    ret_tr = to_torch(ret_tr - ret_tr[0])

        else:        
            if getattr(self, "_load_rotvec", None) is None:
                raise ValueError("This representation is not possible.")
            else:
                pose = self._load_rotvec(ind, frame_ix)    #pose.shape (60, 24, 3)  // (60, 53, 3, 3) // h4w (60, 53, 3)
                if not self.glob:  # self.glob == True
                    pose = pose[:, 1:, :]  
                pose = to_torch(pose)  # torch.Size([60, 24, 3])// torch.Size([60, 53, 3, 3])
                if pose_rep == "rotvec":
                    ret = pose
                elif pose_rep == "rotmat":
                    ret = geometry.axis_angle_to_matrix(pose).view(*pose.shape[:2], 9)
                elif pose_rep == "rotquat":
                    ret = geometry.axis_angle_to_quaternion(pose)
                elif pose_rep == "rot6d":
                    ret = geometry.matrix_to_rotation_6d(geometry.axis_angle_to_matrix(pose))   # ret shape torch.Size([60, 24, 6])
                elif pose_rep == "smplx6d":
                    ret = geometry.matrix_to_rotation_6d(pose)  #from (*, 3, 3) to (*, 6) #  ret -- torch.Size([60, 53, 6])
                elif pose_rep == "smplx3d" :
                    ret = geometry.matrix_to_rotation_6d(geometry.axis_angle_to_matrix(pose))   #ret -- torch.Size([60, 53, 6])
        
        if pose_rep != "xyz" and self.translation:
            padded_tr = torch.zeros((ret.shape[0], ret.shape[2]), dtype=ret.dtype) # padded_tr  torch.Size([60, 6])
            padded_tr[:, :3] = ret_tr
            ret = torch.cat((ret, padded_tr[:, None]), 1)   #torch.Size([60, 25, 6])  //torch.Size([60, 54, 6]) last dim is translation
        ret = ret.permute(1, 2, 0).contiguous()  #torch.Size([25, 6, 60])  //torch.Size([54, 6, 60])//  torch.Size([53, 6, 60])
        
        return ret.float()   

    #add CLIP 
    def get_sign_clip_embeds(self, device, prompts: Optional[List] = None):
        if prompts is not None:
            for prompt in prompts:
                assert '{}' in prompt

        embeds_results = {}
        print("Load CLIP Model...")
        clip_model, _ = clip.load("ViT-B/32", device=device,jit=False)
        with torch.no_grad():
            for sign_class in tqdm(self._action_to_label, desc="Extract CLIP embeddings..."):
                raw_sign_class = sign_class
                embeds_results[raw_sign_class] = []
                if prompts is None:
                    token = clip.tokenize(sign_class).to(device)
                    text_features = clip_model.encode_text(token)
                    embeds_results[raw_sign_class].append(text_features.detach().cpu())
                    continue
                else:
                    for prompt in prompts:
                        sign_class = prompt.format(sign_class)
                        token = clip.tokenize(sign_class).to(device)
                        text_features = clip_model.encode_text(token)
                        embeds_results[raw_sign_class].append(text_features.detach().cpu())    #torch.Size([1, 512])
               
        return embeds_results


    def _get_item_data_index(self, data_index):

        nframes = self._num_frames_in_video[data_index]

        if self.num_frames == -1 and (self.max_len == -1 or nframes <= self.max_len):
            frame_ix = np.arange(nframes)
        else:
            if self.num_frames == -2:
                if self.min_len <= 0:
                    raise ValueError("You should put a min_len > 0 for num_frames == -2 mode")
                if self.max_len != -1:
                    max_frame = min(nframes, self.max_len)
                else:
                    max_frame = nframes

                num_frames = random.randint(self.min_len, max(max_frame, self.min_len))
            else:
                num_frames = self.num_frames if self.num_frames != -1 else self.max_len

            if num_frames > nframes:
                fair = False  # True
                if fair:
                    # distills redundancy everywhere
                    choices = np.random.choice(range(nframes),
                                               num_frames,
                                               replace=True)
                    frame_ix = sorted(choices)
                else:
                    # adding the last frame until done
                    ntoadd = max(0, num_frames - nframes)
                    lastframe = nframes - 1
                    padding = lastframe * np.ones(ntoadd, dtype=int)
                    frame_ix = np.concatenate((np.arange(0, nframes),
                                               padding))

            elif self.sampling in ["conseq", "random_conseq"]:
                step_max = (nframes - 1) // (num_frames - 1)
                if self.sampling == "conseq":
                    if self.sampling_step == -1 or self.sampling_step * (num_frames - 1) >= nframes:
                        step = step_max
                    else:
                        step = self.sampling_step
                elif self.sampling == "random_conseq":
                    step = random.randint(1, step_max)

                lastone = step * (num_frames - 1)
                shift_max = nframes - lastone - 1
                shift = random.randint(0, max(0, shift_max - 1))
                frame_ix = shift + np.arange(0, lastone + 1, step)

            elif self.sampling == "random":
                choices = np.random.choice(range(nframes),
                                           num_frames,
                                           replace=False)
                frame_ix = sorted(choices)

            else:
                raise ValueError("Sampling not recognized.")


        inp, target = self.get_pose_data(data_index, frame_ix) 
        sign_text=self._label_to_action[str(target)] if self._label_to_action is not None else None

        return inp, target, sign_text  #torch.Size([54, 6, 60]) ; target 0

    def get_label_sample(self, label, n=1, return_labels=False, return_index=False):    # use during generation
        if self.split == 'train':
            index = self._train
        else:
            index = self._test

        action = self.label_to_action(label)
        print("debug:", action)
        choices = np.argwhere(np.array(self._actions)[index] == action).squeeze(1)

        if n == 1:
            data_index = index[np.random.choice(choices)]
            x, y, sign_text = self._get_item_data_index(data_index)
            assert (label == y)
            y = label
        else:
            data_index = np.random.choice(choices, n)
            x = np.stack([self._get_item_data_index(index[di])[0] for di in data_index])
            y = label * np.ones(n, dtype=int)
        if return_labels:
            if return_index:
                return x, y, sign_text
            return x, y
        else:
            if return_index:
                return x, data_index
            return x

    def get_label_sample_batch(self, labels): 
        # for generation
        # train_prompt = ["the sign language of {}"]
        train_prompt = None
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        sign_embeds = self.get_sign_clip_embeds(prompts=train_prompt, device=device)

        samples = [self.get_label_sample(label, n=1, return_labels=True, return_index=True) for label in labels]
        
        batch = collate(samples, sign_embeds) 
     
        x = batch["x"]
        mask = batch["mask"]
        upper= batch["upper"]
        signclip = batch['signtext']
        lengths = mask.sum(1)

        return x, upper, mask, signclip ,lengths

    def get_mean_length_label(self, label):
        if self.num_frames != -1:
            return self.num_frames

        if self.split == 'train':
            index = self._train
        else:
            index = self._test

        action = self.label_to_action(label)
        choices = np.argwhere(self._actions[index] == action).squeeze(1)
        lengths = self._num_frames_in_video[np.array(index)[choices]]

        if self.max_len == -1:
            return np.mean(lengths)
        else:
            # make the lengths less than max_len
            lengths[lengths > self.max_len] = self.max_len
        return np.mean(lengths)

    def get_stats(self):
        if self.split == 'train':
            index = self._train
        else:
            index = self._test

        numframes = self._num_frames_in_video[index]
        allmeans = np.array([self.get_mean_length_label(x) for x in range(self.num_classes)])

        stats = {"name": self.dataname,
                 "number of classes": self.num_classes,
                 "number of sequences": len(self),
                 "duration: min": int(numframes.min()),
                 "duration: max": int(numframes.max()),
                 "duration: mean": int(numframes.mean()),
                 "duration mean/action: min": int(allmeans.min()),
                 "duration mean/action: max": int(allmeans.max()),
                 "duration mean/action: mean": int(allmeans.mean())}
        return stats

    def __len__(self):
        num_seq_max = getattr(self, "num_seq_max", -1)
        if num_seq_max == -1:
            from math import inf
            num_seq_max = inf

        if self.split == 'train':
            return min(len(self._train), num_seq_max)
        else:
            return min(len(self._test), num_seq_max)

    def __repr__(self):
        return f"{self.dataname} dataset: ({len(self)}, _, ..)"

    def update_parameters(self, parameters):
        
        self.njoints, self.nfeats, _ = self[0][0].shape #torch.Size([54, 6, 60])  // torch.Size([53, 6, 60])

        parameters["num_classes"] = self.num_classes  
        parameters["nfeats"] = self.nfeats          #6 
        parameters["njoints"] = self.njoints 

    def shuffle(self):
        if self.split == 'train':
            random.shuffle(self._train)
        else:
            random.shuffle(self._test)

    def reset_shuffle(self):
        if self.split == 'train':
            if self._original_train is None:
                self._original_train = self._train
            else:
                self._train = self._original_train
        else:
            if self._original_test is None:
                self._original_test = self._test
            else:
                self._test = self._original_test
