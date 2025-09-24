import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from einops import repeat, rearrange
from pdb import set_trace as st

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        # not used in the final model
        x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)


# only for ablation / not used in the final model
class TimeEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(TimeEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, mask, lengths):
        time = mask * 1/(lengths[..., None]-1)
        time = time[:, None] * torch.arange(time.shape[1], device=x.device)[None, :]
        time = time[:, 0].T
        # add the time encoding
        x = x + time[..., None]
        return self.dropout(x)
    

class Encoder_TRANSFORMER(nn.Module):
    def __init__(self, modeltype, njoints, nfeats, num_frames, num_classes, translation, pose_rep, glob, glob_rot,
                 latent_dim=256, ff_size=1024, num_layers=8, num_heads=4, dropout=0.1,
                 ablation=None, activation="gelu", lang_map_mu_sigma=True, lang_embed_dim=512, **kargs):
        super().__init__()
        
        self.modeltype = modeltype
        upper_flag=True
        if upper_flag:
            self.njoints = 44
        else:     
            self.njoints = njoints
        self.nfeats = nfeats
        # self.num_frames = num_frames
        self.num_frames = 50
        self.num_classes = num_classes
        
        self.pose_rep = pose_rep
        self.glob = glob
        self.glob_rot = glob_rot
        self.translation = translation
        
        self.latent_dim = latent_dim    #256
        
        self.ff_size = ff_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout

        self.ablation = ablation
        self.activation = activation       
        self.input_feats = self.njoints*self.nfeats

        # add clip mapping 
        self.lang_map_mu_sigma=lang_map_mu_sigma
        self.lang_embed_dim = lang_embed_dim

        # mapping control clip_embed or one-hot
        if self.lang_map_mu_sigma:
            self.muQuery= nn.Linear(self.lang_embed_dim, self.latent_dim)
            self.sigmaQuery = nn.Linear(self.lang_embed_dim, self.latent_dim)           
        
        else: #action encoder  
            self.muQuery = nn.Parameter(torch.randn(self.num_classes, self.latent_dim))
            self.sigmaQuery = nn.Parameter(torch.randn(self.num_classes, self.latent_dim))
        
 
        self.skelEmbedding = nn.Linear(self.input_feats, self.latent_dim)
        
        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout)
        
        
        seqTransEncoderLayer = nn.TransformerEncoderLayer(d_model=self.latent_dim,
                                                          nhead=self.num_heads,
                                                          dim_feedforward=self.ff_size,
                                                          dropout=self.dropout,
                                                          activation=self.activation)
        self.seqTransEncoder = nn.TransformerEncoder(seqTransEncoderLayer,
                                                     num_layers=self.num_layers)

    def forward(self, batch):
        # import pdb; pdb.set_trace()
        
        x, y, mask = batch["upper"], batch["y"], batch["mask_en"]   #change x to upper size=[20,43,6,60]  
        
        bs, njoints, nfeats, nframes = x.shape
        x = x.permute((3, 0, 1, 2)).reshape(nframes, bs, njoints*nfeats)
        x = self.skelEmbedding(x) 

        # addin the mu and sigma queries
        if self.lang_map_mu_sigma:
            # add positional encoding
            lang_embed = batch['signtext']
            mu = self.muQuery(lang_embed)
            sigma = self.sigmaQuery(lang_embed)
            xseq = torch.cat([mu[None], sigma[None], x], dim=0)
            
        else:
            # adding the mu and sigma queries           
            xseq = torch.cat((self.muQuery[y][None], self.sigmaQuery[y][None], x), axis=0)

        # add positional encoding
        xseq = self.sequence_pos_encoder(xseq)
        # create a bigger mask, to allow attend to mu and sigma
        muandsigmaMask = torch.ones((bs, 2), dtype=bool, device=x.device)
        maskseq = torch.cat((muandsigmaMask, mask), axis=1)
        # import pdb; pdb.set_trace()
        final = self.seqTransEncoder(xseq, src_key_padding_mask=~maskseq)
        mu = final[0]   # dims 256
        logvar = final[1]
            
        return {"mu": mu, "logvar": logvar}


class Decoder_TRANSFORMER(nn.Module):
    def __init__(self, modeltype, njoints, nfeats, num_frames, num_classes, translation, pose_rep, glob, glob_rot,
                 latent_dim=256, ff_size=1024, num_layers=4, num_heads=4, dropout=0.1, activation="gelu",
                 ablation=None, lang_map_mu_sigma=True, lang_embed_dim=512, **kargs):
        super().__init__()

        self.modeltype = modeltype
        self.njoints = njoints
        self.nfeats = nfeats
        self.num_frames = num_frames
        self.num_classes = num_classes
        
        self.pose_rep = pose_rep
        self.glob = glob
        self.glob_rot = glob_rot
        self.translation = translation
        
        self.latent_dim = latent_dim
        
        self.ff_size = ff_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout

        self.ablation = ablation

        self.activation = activation
                
        self.input_feats = self.njoints*self.nfeats
        self.lang_map_mu_sigma = lang_map_mu_sigma
        self.lang_embed_dim = lang_embed_dim

        if self.lang_map_mu_sigma:
            self.actionBiases = nn.Linear(self.lang_embed_dim, self.latent_dim)
        else:
            self.actionBiases = nn.parameter.Parameter(torch.randn(self.num_classes, self.latent_dim))

        if self.ablation == "time_encoding":
            self.sequence_pos_encoder = TimeEncoding(self.dropout)
        else:
            self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout)
        
        seqTransDecoderLayer = nn.TransformerDecoderLayer(d_model=self.latent_dim,
                                                          nhead=self.num_heads,
                                                          dim_feedforward=self.ff_size,
                                                          dropout=self.dropout,
                                                          activation=activation)
        self.seqTransDecoder = nn.TransformerDecoder(seqTransDecoderLayer,
                                                     num_layers=self.num_layers)
        
        # self.finallayer = nn.Linear(self.latent_dim, self.input_feats)
        self.finallayer = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim),
            nn.GELU() if self.activation == 'gelu' else nn.ReLU(),
            nn.Linear(self.latent_dim, self.input_feats)
        )
        
    def forward(self, batch):

        #dict_keys(['x', 'upper', 'y', 'lengths', 'mask', 'signtext', 'x_mesh', 'x_joint3d', 'mask_en', 'mu', 'logvar', 'z'])
        z, y, mask, lengths = batch["z"], batch["y"], batch["mask"], batch["lengths"]  
        bs, latent_dim = z.shape
        nframes= 60
        njoints, nfeats = self.njoints, self.nfeats

        # shift the latent noise vector to be the action noise
        if self.lang_map_mu_sigma:
            lang_embed = batch['signtext']
            bias = self.actionBiases(lang_embed)
        else:
            bias = self.actionBiases[y]

        z = z + bias  #size([20, 256])
        z = repeat(z, 'b c -> t b c', t=nframes)
                   
        timequeries = torch.zeros(nframes, bs, latent_dim, device=z.device)
        
        # only for ablation / not used in the final model
        if self.ablation == "time_encoding":
            timequeries = self.sequence_pos_encoder(timequeries, mask, lengths)
        else:
            timequeries = self.sequence_pos_encoder(timequeries) # t b c 

        #
        output = self.seqTransDecoder(tgt=timequeries, memory=z,
                                      tgt_key_padding_mask=~mask)
        
        output = self.finallayer(output).reshape(nframes, bs, njoints, nfeats)
        
        # zero for padded area
        output[~mask.T] = 0
        output = output.permute(1, 2, 3, 0)   #torch.Size([60, 20, 54, 6])
        
        batch["output"] = output
        return batch

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(
            0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: t, b, c
        x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)


# only for ablation / not used in the final model
class TimeEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(TimeEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, mask, lengths):
        time = mask * 1/(lengths[..., None]-1)
        time = time[:, None] * \
            torch.arange(time.shape[1], device=x.device)[None, :]
        time = time[:, 0].T
        # add the time encoding
        x = x + time[..., None]
        return self.dropout(x)
