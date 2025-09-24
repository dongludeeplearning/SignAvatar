import importlib

JOINTSTYPES = ["a2m", "a2mpl", "smpl", "vibe", "vertices", "smplx"]

LOSSES = ["rc", "kl", "rcmesh", "rcjoint3d", "hand"]  

MODELTYPES = ["cvae"]  # not used: "cae"
ARCHINAMES = ["fc", "transformer", "autotrans"]


def get_model(parameters):
    modeltype = parameters["modeltype"]  #cvae
    archiname = parameters["archiname"]  #transformer 

    archi_module = importlib.import_module(f'.architectures.{archiname}', package="models")
    Encoder = archi_module.__getattribute__(f"Encoder_{archiname.upper()}")
    Decoder = archi_module.__getattribute__(f"Decoder_{archiname.upper()}")

    model_module = importlib.import_module(f'.modeltype.{modeltype}', package="models")
    Model = model_module.__getattribute__(f"{modeltype.upper()}")

    encoder = Encoder(**parameters)
    decoder = Decoder(**parameters)
    
    parameters["outputxyz"] = "rcmesh" in parameters["lambdas"]
    
    return Model(encoder, decoder, **parameters).to(parameters["device"])  # CVAE(encoder, decoder)
