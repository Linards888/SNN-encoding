"""General settings used by every part of the project.

Change a number here and every script picks it up. Settings that belong to
only one encoding (like how long a burst is) live in that encoding's own file
in the spike_encodings/ folder.
"""

import os

# ---------- pictures ----------
SIZE = 32              # pictures are shrunk to SIZE x SIZE pixels (one input each)

# ---------- neurons ----------
STEPS = 50             # time steps each picture is shown for
DECAY = 0.9            # membrane leak per step (closer to 1 = leaks slower)
THRESHOLD = 1.0        # membrane potential that makes a neuron fire

# ---------- encoding ----------
SPIKE_BUDGET = 60.0    # average number of input spikes per time step (rate codes)
ACTIVE = 0.1           # darkness a pixel needs before one-spike codes fire at all

# ---------- training ----------
TRAIN = 2000           # training pictures
TEST = 400             # test pictures (new ones, never trained on)
EPOCHS = 0             # passes over the training pictures; 0 = keep learning until you press q
COPIES = 4             # how many copies of the same network learn side by side
START_NOISE = 0.01     # how differently the copies start: size of the random starting weights
                       #   (0 = all copies start the same; they still see pictures in another order)
LR = 0.5               # learning rate: how big each weight change is
BATCH = 32             # pictures per weight change
SEED = "snn"           # seed for the pictures and the spikes
CHECK = 400            # training pictures used to measure accuracy after each epoch
CHUNK = 500            # pictures simulated at once (keeps memory low; copies learning
                       #   together also count: CHUNK // BATCH copies at a time)

# ---------- speed ----------
DEVICE = "auto"        # where spikes and neurons are computed: "auto" = the graphics card (GPU)
                       #   if PyTorch can use one, else the CPU; or force "cuda" or "cpu"

# ---------- saving ----------
SAVE_EVERY = 30        # while learning, write the networks to results/ at most every this many
                       #   seconds (every epoch is still tested; stopping always saves)
# every training run is saved in its own folder here, next to this file
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
