# SNN-encoding

**Everything is explained in [GUIDE.md](GUIDE.md)**: every file, function, encoding, setting, result and term.

A small spiking neural network (NumPy + PyTorch, on the graphics card if there is one) that learns to recognise 8 shapes,
with 9 different ways of turning a picture into spikes.

## Run it

    python simple_snn.py                      asks the settings, then every encoding learns until you press q
    python simple_snn.py -y                   don't ask, use the values in settings.py
    python simple_snn.py --copies 8           answer a question up front (it's then not asked)
    python simple_snn.py --list-encodings     list the encodings
    python snn_stats.py                       browse the stats of every run

All 9 encodings learn together every time. At the start it asks how many
copies (clones) of each encoding learn, how differently they start, the epoch
limit (0 = until you press q), the number of pictures, the learning rate and
the time steps. Press Enter to keep the value in [brackets] (from `settings.py`).

While they learn you see every network live: how far through the epoch it is,
its accuracy right now, its test accuracy after each epoch and a chart.
Every network is saved every 30 seconds while learning (and when you stop), so `snn_stats.py` shows them live too.

All the raw data is saved as CSV as well:

| file | what's in it |
|---|---|
| `results/all_runs.csv` | one row per network: accuracies, spikes, settings |
| `results/all_epochs.csv` | one row per network per epoch |
| `results/<run>/stats.csv` | all single numbers of that network |
| `results/<run>/history.csv` | accuracy after every epoch |
| `results/<run>/confusion.csv` | which shape was guessed for which |
| `results/<run>/weights.csv` | every weight (one row per output neuron) |

Needs NumPy, Pillow and matplotlib (`sudo dnf install python3-numpy python3-matplotlib`)
and PyTorch: get the command from https://pytorch.org/get-started/locally/ (pick CUDA for
an NVIDIA graphics card, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu130`;
or CPU without one). It runs on the GPU when it can (`DEVICE` in `settings.py`).

## Files

| file | what it does |
|---|---|
| `settings.py` | general settings: picture size, time steps, leak, learning rate, ... |
| `shape_seeds.py` | draws the shape pictures from seeds |
| `data.py` | pictures → darkness numbers (the data set) |
| `spike_encodings/` | one file per encoding: darkness numbers → spikes |
| `backend.py` | where the maths runs: the GPU (PyTorch + CUDA) if there is one, else the CPU |
| `network.py` | the leaky integrate-and-fire neurons and how the answer is picked |
| `learning.py` | how the weights are trained |
| `live.py` | the live screen while networks learn (q stops and saves) |
| `tui.py` | drawing the coloured screens in the terminal |
| `results.py` | saves every run to `results/` and loads them back |
| `report.py` | the text tables, bars and charts |
| `plots.py` | PNG pictures of the network |
| `simple_snn.py` | the command line for training and guessing |
| `snn_stats.py` | the terminal browser for all saved runs |
