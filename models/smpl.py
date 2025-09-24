import numpy as np
import torch

import contextlib

from smplx import SMPLLayer as _SMPLLayer
from smplx import SMPLXLayer
from smplx.lbs import vertices2joints
from config import SMPLX_MODEL_PATH



class SMPLX(SMPLXLayer):

    def __init__(self, model_path=SMPLX_MODEL_PATH, **kwargs):
        
        # import pdb; pdb.set_trace()
        kwargs["model_path"] = model_path    
        super(SMPLX, self).__init__(**kwargs)
        

        
    def forward(self, *args, **kwargs):
        
        smplx_output = super(SMPLX, self).forward(*args, **kwargs)   
        output = {"vertices": smplx_output.vertices}
        output["joints"] = smplx_output.joints 
        return output


