from .models.stgcn import STGCN

def get_model(parameters):

    layout, use_pose= "smplx", True
    nfeat = 6 if use_pose else 3
    model = STGCN(in_channels=nfeat,
                  num_class=parameters["num_classes"],
                  graph_args={"layout": layout, "strategy": "spatial"},
                  edge_importance_weighting=True,
                  device=parameters["device"])
    
    model = model.to(parameters["device"])
    return model
    
