# The complete guide to SNN-encoding

This guide explains **everything** in this project: what a spiking neural
network is, how every file and every function works, all 9 encodings, every
setting, every number you see on screen and in the saved files, what the
results so far mean, and a glossary of the terms used here and of the
important ones that are *not* used here.

You can read it top to bottom (each part builds on the one before) or jump to
a part from the list below.

1. [The project in one minute](#1-the-project-in-one-minute)
2. [How to run it](#2-how-to-run-it)
3. [The whole pipeline at a glance](#3-the-whole-pipeline-at-a-glance)
4. [Background: real neurons and spiking neurons](#4-background-real-neurons-and-spiking-neurons)
5. [Step 1: making the pictures (`shape_seeds.py`)](#5-step-1-making-the-pictures-shape_seedspy)
6. [Step 2: turning pictures into numbers (`data.py`)](#6-step-2-turning-pictures-into-numbers-datapy)
7. [Step 3: turning numbers into spikes (`spike_encodings/`)](#7-step-3-turning-numbers-into-spikes-spike_encodings)
8. [Step 4: the spiking network (`network.py`)](#8-step-4-the-spiking-network-networkpy)
9. [Step 5: learning (`learning.py`)](#9-step-5-learning-learningpy)
10. [Copies (clones) and how they start differently](#10-copies-clones-and-how-they-start-differently)
11. [Live training (`live.py`)](#11-live-training-livepy)
12. [Testing and measuring a network (`results.evaluate`)](#12-testing-and-measuring-a-network-resultsevaluate)
13. [Saving: folders, JSON and CSV files (`results.py`)](#13-saving-folders-json-and-csv-files-resultspy)
14. [Seeing the stats (`snn_stats.py`, `report.py`, `tui.py`)](#14-seeing-the-stats-snn_statspy-reportpy-tuipy)
15. [The PNG pictures (`plots.py`)](#15-the-png-pictures-plotspy)
16. [The command line (`simple_snn.py`)](#16-the-command-line-simple_snnpy)
17. [Every setting (`settings.py`)](#17-every-setting-settingspy)
18. [Every file and function, one by one](#18-every-file-and-function-one-by-one)
19. [The results so far, and what they mean](#19-the-results-so-far-and-what-they-mean)
20. [Limits of this project, and ideas](#20-limits-of-this-project-and-ideas)
21. [Glossary: terms used in this project](#21-glossary-terms-used-in-this-project)
22. [Glossary: terms NOT used in this project](#22-glossary-terms-not-used-in-this-project)

---

## 1. The project in one minute

The computer draws thousands of small black-and-white pictures of **8 shapes**:
circle, ellipse, square, rectangle, triangle, pentagon, hexagon and star.

A **spiking neural network (SNN)** has to learn to say which shape is in a
picture. A spiking network doesn't work with ordinary numbers the way a normal
neural network does. Its neurons talk with **spikes**: short "blips" at
particular moments in time, like the neurons in a brain.

So before the network can see a picture, the picture has to be turned into
spikes. There are many ways to do that, called **encodings**. This project has
**9 encodings**, and the main question it answers is:

> **Which way of turning a picture into spikes lets the network learn best?**

All 9 encodings learn side by side, each with several **copies** (clones) that
start slightly differently, so you can see both which encoding is best and how
much of the result is just luck.

---

## 2. How to run it

Everything needs Python with NumPy, Pillow, matplotlib and PyTorch. On Fedora:

```bash
sudo dnf install python3-numpy python3-matplotlib
```

PyTorch does the heavy maths (making spikes, simulating the neurons,
learning). With an NVIDIA graphics card it runs there, which is several times
faster; without one it runs on the CPU. Get the install command for your
computer from <https://pytorch.org/get-started/locally/> (pick a CUDA version
for an NVIDIA card, or CPU). For example on Windows with an NVIDIA card:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

When it starts it says where it runs, e.g. `on the GPU (NVIDIA GeForce RTX 3060
Laptop GPU)`. Force one with `DEVICE` in `settings.py` (section 17).

| command | what it does |
|---|---|
| `python simple_snn.py` | asks the settings, then all 9 encodings learn until you press **q** |
| `python simple_snn.py -y` | same, but doesn't ask: uses the values in `settings.py` |
| `python simple_snn.py --copies 8 --epochs 20` | gives answers up front (those questions are then skipped) |
| `python simple_snn.py --list-encodings` | prints the table of encodings |
| `python simple_snn.py --predict picture.png` | guesses the shape in your own picture |
| `python snn_stats.py` | the stats browser for every saved training |
| `python snn_stats.py --compare` | prints the comparison of encodings |
| `python shape_seeds.py --count 20` | draws 20 shape pictures into `shapes/` |

---

## 3. The whole pipeline at a glance

```
  shape_seeds.py            data.py              spike_encodings/             network.py
┌────────────────┐   ┌────────────────────┐   ┌────────────────────┐   ┌─────────────────────┐
│ seed → 128×128 │ → │ cut out the shape, │ → │ darkness → spikes  │ → │ 8 spiking neurons,  │
│ picture        │   │ shrink to 32×32,   │   │ over 50 time steps │   │ one per shape; the  │
│ of one shape   │   │ 1024 darkness      │   │ (9 different ways) │   │ one that fires most │
└────────────────┘   │ numbers 0..1       │   └────────────────────┘   │ is the answer       │
                     └────────────────────┘                            └──────────┬──────────┘
                                                                                  │
  learning.py:  compare the answer with the right one, change the weights ────────┘
  live.py:      do this for every encoding × copy, batch after batch, live on screen
  results.py:   test after every epoch, save JSON + CSV + weights
  snn_stats.py: browse everything that was saved
```

---

## 4. Background: real neurons and spiking neurons

### A real neuron

A brain cell (**neuron**) has an electric voltage across its skin, its
**membrane potential**. Other neurons connect to it through **synapses**. When
one of them fires, it gives this neuron a small push up (an **excitatory**
synapse) or down (an **inhibitory** synapse). The potential also slowly
**leaks** back to rest. When the potential crosses a **threshold**, the
neuron fires a **spike** (an action potential): a short electric pulse that
travels on to the next neurons. After that the potential drops back down.

The information is not in the size of a spike (spikes all look the same) but
in **how many** spikes there are and **when** they come. That's why there are
so many encodings: they are different answers to "what does a spike mean?"

### The model used here: leaky integrate-and-fire (LIF)

The project uses the simplest common spiking neuron, the **leaky
integrate-and-fire** neuron. Every time step:

```
v = v × DECAY + (sum of weights of the inputs that spiked)     ← leak, then integrate
if v ≥ THRESHOLD:  spike, and v = 0                              ← fire, then reset
```

* **leaky**: `v × 0.9` loses 10 % of the potential every step, so old input
  slowly fades away.
* **integrate**: the input pushes are added up.
* **fire**: crossing the threshold (1.0) makes a spike.
* **reset**: after a spike the potential starts again at 0.

A **weight** is the strength of one connection (synapse). A positive weight
pushes the potential up (excites), a negative weight pulls it down (calms,
inhibits). **Learning means changing the weights.**

### The network in this project

It is a **single layer**: every input (every pixel, or every pixel's few
input neurons) is connected to each of the **8 output neurons**, one per
shape. There are no hidden layers in between.

```
 1024 inputs (one per pixel)           8 output neurons
     ○ ─────────┬─── weight ───►  ● circle
     ○ ─────────┼─── weight ───►  ● ellipse
     ○ ─────────┼─── ...    ───►  ● square
     ⋮          ⋮                  ⋮
     ○ ─────────┴─── weight ───►  ● star
```

So there are `8 × 1024 = 8192` weights for most encodings (more for the
encodings with several inputs per pixel). The picture is shown for **50 time
steps**. The output neuron that fires the most spikes in those 50 steps is
the network's answer.

---

## 5. Step 1: making the pictures (`shape_seeds.py`)

### Why seeds?

Every picture is made from a **seed**, a number that fixes all the random
choices (size, position, rotation, outline or filled...). The same seed always
makes exactly the same picture, on any computer, so a seed is a tiny recipe.
That makes every experiment **reproducible**: run the same training twice and
you get the same pictures.

### Where a seed comes from (`parse_seed`)

* **a number** (`42`) is used as it is (cut to 64 bits);
* **a hex number** (`0x9f3c...`) the same;
* **text** (like the default seed `"snn"`) is put through **SHA-256** (a
  cryptographic hash function) and the first 8 bytes become the seed, so any
  text gives a well-mixed number;
* **no seed** (only in `shape_seeds.py` itself): 64 random bits from the
  operating system (`secrets.randbits`).

### One seed, many pictures (`child_seed`)

A whole set of pictures has one **master seed**. Picture number `i` gets its
own **child seed**:

```python
child_seed(master, i) = splitmix64(master XOR splitmix64(i + 1))
```

So picture 7 of a set is always the same picture, no matter how many pictures
you make. The training set and the test set use different master seeds
(`child_seed(master, 0)` and `child_seed(master, 1)`), so they never share a
picture.

### The random number generator

The project writes its own generator instead of Python's `random`, so results
can never change when Python changes:

* **SplitMix64** (`splitmix64`): a function that scrambles a 64-bit number
  into a very different-looking 64-bit number. It is used to mix seeds and to
  fill the generator's starting state. It adds the "golden ratio" constant
  `0x9E3779B97F4A7C15`, then shifts, XORs and multiplies.
* **Xoroshiro128++** (`class Xoroshiro128pp`): the actual generator (by
  Blackman and Vigna; modern Minecraft uses it for worlds). Its state is two
  64-bit numbers `s0, s1`. Each `next_u64()` makes one 64-bit random number
  from them using **rotations** (`rotl`: shift the bits left and wrap the
  ones that fall off around to the right), XOR and shifts. If the state were
  all zeros it would stay zero forever, so that case is fixed by setting
  `s1 = 1`.
* `random()`: a float in [0, 1): it takes the top 53 bits (a float has 53
  bits of precision) and divides by 2^53.
* `uniform(a, b)`: a float between a and b.
* `randint(a, b)`: a whole number from a to b **without bias**. It throws away
  the few top values that would make some results slightly more likely
  (**rejection sampling**).
* `choice(items)`: one random item from a list.

### Drawing a shape (`render` and `make_shape`)

`render(seed, shape, style)` always takes the random numbers **in the same
order**: first a shape, then a style, then a line width (1 to 3 pixels), then
(only when colour is on) a colour, then the shape's geometry. Because the
order never changes, forcing `shape="star"` only changes the shape and
leaves everything else as the seed decided. The training data always forces
the shape (so the classes are balanced) and lets the seed choose the rest.

The picture is **128 × 128** pixels, white background, black ink.
`make_shape` picks:

* an outer **radius** between 14 and 54 pixels,
* a **centre** that keeps the whole shape inside the picture (3 pixels of margin),
* a **rotation** (`turn`) between 0 and 360°,

and then, per shape:

| shape | how it's built |
|---|---|
| circle | a circle with that radius |
| ellipse | 96 points around an ellipse; the short radius is 35–80 % of the long one; rotated |
| square | a rotated square whose corners touch the circle |
| rectangle | a rotated box, short side 30–75 % of the long side |
| triangle | 3 corners on the circle, each gap at least 60° so there are no thin slivers |
| pentagon / hexagon | regular 5 / 6 corners on the circle |
| star | 5, 6 or 7 points; the inner corners are at 38–55 % of the radius |

**Style**: `outline` (only the edge, 1–3 pixels wide) or `filled` (solid).

### `shape_seeds.py` as its own program

`python shape_seeds.py` saves pictures as `shapes/shape_001.png`, `002`, ...
(`next_number` finds the next free number), adds a row to `shapes/seeds.csv`
(seed, shape, style, colour, file) so any picture can be made again, and opens
a single picture in your image viewer (`open_file`). Options: `--seed`,
`--count`, `--shape`, `--style`, `--colour`, `--out`, `--no-open`.
(The doc text at the top of the file still mentions `pixel_drawer.py` and
`pixel_viewer.py`; those files were deleted from the project.)

---

## 6. Step 2: turning pictures into numbers (`data.py`)

### `image_to_darkness(image, size=32)`

1. **Greyscale**: the picture becomes one brightness value per pixel (0 =
   black, 255 = white).
2. **Find the shape**: all pixels darker than 225 count as "ink".
3. **Cut it out**: a **square** box around the ink, centred on it, with 2
   pixels of margin. A square box keeps the shape's proportions, so a long
   rectangle stays long.
4. **Shrink** to 32 × 32 with the **BOX** filter: each small pixel is the
   average of the big pixels it covers. So a thin line becomes grey, not
   lost.
5. **Darkness**: `1 − brightness / 255`, so **0 = white, 1 = black**.
6. **Flatten**: the 32 × 32 grid becomes one row of **1024 numbers**, read
   row by row.

**Why the cutting out?** A one-layer network has one weight per pixel. If the
same shape appears in a different place, completely different pixels light
up and the weights don't fit any more. Cutting out the shape removes
**position** and **size**, so the network only has to deal with **rotation**
and **outline vs filled**. (A network with convolution would handle position
itself; see the glossary.)

### `make_dataset(master_seed, count, shapes)`

Makes `count` pictures. Picture `i` has label `i % 8` (circle, ellipse, ...,
star, circle, ...), so every shape appears equally often (**balanced
classes**): 2000 training pictures = 250 of each shape. Returns:

* `pictures`: an array of shape `(count, 1024)`,
* `labels`: the shape number of each picture (0 = circle ... 7 = star).

### `load_picture(path)`

Reads any picture file and runs it through `image_to_darkness`. Used by
`--predict`.

---

## 7. Step 3: turning numbers into spikes (`spike_encodings/`)

### What every encoding does

An encoding takes darkness values shaped `(pictures, pixels)` and returns
**input spikes** shaped `(steps, pictures, inputs)`: for each of the 50 time
steps, for each picture, a value for every input neuron. For most encodings
that value is 0 (no spike) or 1 (spike).

Every encoding file has an `encode(darkness, steps, rng)` function and an
`ENCODING` record (`common.py`) with:

| field | meaning |
|---|---|
| `name` | short name, e.g. `rate` |
| `family` | what kind of code it is: rate, temporal, population, change, analog |
| `channels` | input neurons per pixel (1, or 4 for population, 2 for delta) |
| `target_rate` | how often the right output neuron should fire while learning (0 = "just one spike") |
| `summary` | one line describing it |
| `encode` | the function |
| `fold` | for multi-channel encodings: turns the weights back into one value per pixel, for pictures |

### The spike budget (`common.intensities`)

Most encodings first call `intensities(darkness)`:

```python
intensity = clip(darkness × SPIKE_BUDGET / (total darkness of the picture), 0, 1)
```

This scales each picture so that the intensities add up to **60**
(`SPIKE_BUDGET`). An intensity is used as a **firing chance per step**, so
every picture sends about **60 spikes per time step**, whatever it looks like.

Why? A big filled shape has ~600 dark pixels and a thin outline maybe ~150.
Without the budget the filled shape would send 4× more spikes and drive the
output neurons 4× harder, and one set of weights can't fit both. With it, a
pixel of a thin outline gets intensity ~0.4 and a pixel of a filled shape
~0.1: the same total.

`clip(…, 0, 1)` is needed because a chance can't be more than 1.

### The 9 encodings

#### 1. `rate`: rate coding (Poisson)

*File `rate.py`. Family: rate. 1 input per pixel. Target rate 0.5.*

Every step, every pixel fires with chance = its intensity:

```python
spikes = random numbers (steps, pictures, pixels) < intensity
```

A pixel with intensity 0.4 fires on about 20 of the 50 steps, but *which*
steps is random. This is how many real neurons seem to work (roughly a
**Poisson process**) and it's the most common encoding. Its weakness is the
**noise**: the count wobbles (20 ± 3.5 spikes), so the same picture gives a
slightly different answer each time.

#### 2. `regular`: regular rate coding

*File `regular.py`. Family: rate. Target rate 0.5.*

The same rates as `rate`, but evenly spaced, with no randomness. Every pixel
has a counter that grows by its intensity each step and fires whenever the
counter passes a whole number:

```python
counter(t) = floor(t × intensity + start)
spike at step t if counter(t+1) > counter(t)
```

Intensity 0.25 fires exactly every 4th step. The `start` offset is
`(pixel number × 0.618…) mod 1` (the **golden ratio**), which spreads the
starting points evenly so pixels with the same intensity don't all fire on
the same step.

#### 3. `burst`: burst coding

*File `burst.py`. Family: rate. Target rate 0.5. `BURST_PERIOD = 10`.*

Every 10 steps a pixel fires a **burst**: several spikes in a row. The burst
is `intensity × 10` steps long, rounded up or down at random so the average is
right (intensity 0.43 → 4.3 on average: 4 spikes 70 % of the time, 5 spikes 30 %). Same
average number of spikes as `rate`, just bunched together at the start of each
10-step window. Some real neurons (for example in the thalamus) fire bursts.

#### 4. `phase`: phase coding (weighted spikes)

*File `phase.py`. Family: temporal. Target rate 0.5. `PHASE_BITS = 8`.*

The intensity is written as an **8-bit binary number** (0–255). The 50 steps
are split into rounds of 8 steps (**phases**). In each round the pixel sends
its 8 bits, the biggest bit first, one per step. A spike in phase `k` is
**worth** `8 × 0.5^(k+1)`: 4 for the first bit, 2 for the second, then 1, 0.5,
..., down to 1/32 for the last bit.

Example, intensity 0.75 → 191 → binary `10111111` → spikes worth 4, –, 1, 0.5,
0.25, 0.125, 0.0625, 0.03125. These spikes are **graded** (not just 0 or 1),
which is unlike most spiking codes. The total drive equals the intensity per
step, the same as `rate`, but with no randomness at all.

#### 5. `ttfs`: time to first spike (latency coding)

*File `ttfs.py`. Family: temporal. Target rate 0 (one spike). Uses `ACTIVE = 0.1`.*

Every pixel fires **at most once**. The darker it is, the **sooner**:

```python
when = round((1 − darkness) / (1 − ACTIVE) × (steps − 1))
```

Black (1.0) fires at step 0, a pixel at darkness 0.1 fires at step 49, and
pixels lighter than `ACTIVE = 0.1` never fire. It uses the *raw* darkness, not
the spike budget. It's very **efficient** (about 306 spikes per picture
instead of ~3000) and real eyes do send the first spikes from the strongest
input. But this network only counts output spikes, so it can't use the
timing very well (see the results).

#### 6. `rank`: rank order coding

*File `rank.py`. Family: temporal. Target rate 0.2. Uses `ACTIVE`.*

Also one spike per pixel, but only the **order** matters: the darkest pixel
first, the next darkest second, and so on, spread evenly over all 50 steps:

```python
when = rank × steps ÷ (number of active pixels)
```

Pixels that are equally dark get a tiny random nudge (`× 1e-6`) so their order
is random. The exact darkness is thrown away; only "darker than" survives.
`np.argsort(np.argsort(...))` is the trick that turns values into ranks.

#### 7. `population`: population coding

*File `population.py`. Family: population. **4 inputs per pixel**. Target rate 0.5.*

Every pixel has **4 input neurons**, each with a favourite darkness
(**centres** 0, ⅓, ⅔ and 1: "likes white", "likes light grey", "likes dark
grey", "likes black"). How strongly each one responds follows a **bell curve**
(**Gaussian tuning curve**, width 0.2):

```python
response = exp(−(darkness − centre)² / (2 × 0.2²))
```

A black pixel makes the "likes black" neuron fire a lot and the others hardly
at all. The responses are then scaled to a budget of 60 × 4 = 240 chances per
step and turned into random spikes like `rate`. Real brains use population
codes a lot (for example for the direction of movement).

Because **white** pixels now also make spikes (the "likes white" neuron), the
network can learn from where the shape is **not**, as well as from where it
is. That makes 4096 inputs and 32 768 weights. `fold()` turns the 4 weights
of each pixel back into one number for the weight pictures: dark-liking
weights count positive, white-liking ones negative.

#### 8. `delta`: delta / temporal-contrast coding (event camera)

*File `delta.py`. Family: change. **2 inputs per pixel** (ON and OFF). Target rate 0.3.*

This copies how an **event camera** (a **dynamic vision sensor**, DVS) and the
retina work: they react to **change**, not to light itself. A still picture
never changes, so the picture is **jiggled**: every step it moves one pixel
around a tiny square (right, down, left, up, repeat; `DELTA_PATH`, using
`np.roll` with wrap-around). Each pixel has:

* an **ON** neuron that fires when the pixel got darker by more than
  `DELTA_THRESHOLD = 0.1` since the last step,
* an **OFF** neuron that fires when it got lighter by more than 0.1.

So **only edges make spikes**, and the ON/OFF pair also tells which side of
the edge is dark. Inputs: first all 1024 ON neurons, then all 1024 OFF
neurons (2048 inputs). `fold()` adds ON + OFF weights for the pictures.

Why it does so well: a filled square and an outlined square have the **same
edges**, so the network sees them almost the same way. That removes the hardest
difference for the other encodings (outline vs filled).

#### 9. `direct`: direct (current) coding

*File `direct.py`. Family: analog. Target rate 0.5.*

**No spikes at all**: the intensity is fed into the output neurons as a
steady **current**, the same value every step. Many SNNs do this for their
first layer. It's the **baseline**: the input has no randomness and no timing,
so it shows what the same neurons and learning rule do without any spike
encoding.

### Summary of the 9

| encoding | family | inputs/pixel | spikes per picture* | random? | target spikes of the right neuron |
|---|---|---|---|---|---|
| rate | rate | 1 | ~2980 | yes | 25 |
| regular | rate | 1 | ~2980 | no (fixed) | 25 |
| burst | rate | 1 | ~2980 | a little | 25 |
| phase | temporal | 1 | ~3030 (weighted) | no | 25 |
| ttfs | temporal | 1 | ~306 | no | 1 |
| rank | temporal | 1 | ~306 | ties only | 10 |
| population | population | 4 | ~12 000 | yes | 25 |
| delta | change | 2 | ~6300 | no | 15 |
| direct | analog | 1 | ~2980 (current, not spikes) | no | 25 |

\* measured: the `in_spikes` number in the stats.

### The `__init__.py` file

* `ENCODINGS`: the dict `name → ENCODING`, in a fixed order (rate, regular,
  burst, phase, ttfs, rank, population, delta, direct). This order is also
  the encoding number `e` used for random seeds.
* `encode(darkness, steps, rng, name)`: calls the right encoding.
* `pixel_view(name, weights)`: uses `fold` if the encoding has one.
* `describe()`: the table printed by `--list-encodings`.

The folder is called `spike_encodings` and not `encodings` because Python
already has a built-in module called `encodings`, and the folder would hide
it.

**To add an encoding:** copy one of the files, change `encode` and the
`ENCODING` line, and add it to the import and the tuple in `__init__.py`. It
will then automatically learn along with the others.

---

## 8. Step 4: the spiking network (`network.py`)

### `run_network(weights, spikes, record=False)`

The simulation. `weights` is `(8, inputs)`, `spikes` is `(50, pictures,
inputs)`. Many pictures are simulated at once (a **batch**) using matrix
multiplication.

```python
current = spikes @ weights.T           # (50, pictures, 8): input to every neuron at every step
v = zeros (pictures, 8)                # every neuron starts at 0
for t in 0..49:
    v = v * 0.9 + current[t]               # leak, then add the weights of inputs that spiked
    peak = max(peak, v)                    # remember the highest potential
    fired = v >= 1.0
    counts += fired                         # count the spikes
    v[fired] = 0                            # reset neurons that fired
```

`spikes @ weights.T` (matrix multiplication) adds, for every output neuron,
the weights of all inputs that spiked at each step. The input doesn't depend
on what the output neurons do, so this is done for all 50 steps at once
before the loop: one big multiplication is much faster than 50 small ones.

It runs with PyTorch on `backend.DEVICE` (the GPU when there is one; see
`backend.py` below), takes NumPy arrays or tensors and returns tensors. It can
also simulate several networks at once: weights `(copies, 8, inputs)` and
spikes `(50, copies, pictures, inputs)` give counts `(copies, pictures, 8)`.
That is how the copies of an encoding learn together (section 9). There is no **refractory
period** (a neuron can fire on every step), so a neuron fires at most 50
times per picture.

It returns the **spike counts** `(pictures, 8)` and the **peak** potential of
each neuron. With `record=True` (for the raster picture) it also returns the
output spikes and the potential at every step.

### `score(counts, peak)`: picking the answer

```python
score = counts + 0.5 × tanh(peak / THRESHOLD)
```

The most spikes wins. `0.5 × tanh(...)` is always between −0.5 and +0.5, so
it can never beat a difference of even one spike; it only breaks **ties**.
Ties happen a lot with `ttfs`, where the output neurons often fire 0 or 1
times: then the neuron whose potential got highest wins. Without this, a
picture where nobody fired would always be guessed as "circle" (the first
neuron).

### `predict(weights, darkness, steps, rng, encoding)`

Encodes and simulates pictures in chunks of `CHUNK = 500` (encoding 2000
pictures at once would need gigabytes of memory), and returns the guesses
(`argmax` of the score) and the spike counts as NumPy arrays.

### `accuracy(...)`

Fraction of pictures guessed right. (Kept for small scripts; the main program
uses `results.evaluate`.)

---

## 9. Step 5: learning (`learning.py`)

### The idea

After each batch of 32 pictures, every weight is nudged:

```
change = learning rate × (wanted spikes − actual spikes) × (how much that input fired)
```

* If the **right** neuron fired **too little**, the weights from the inputs
  that were active get **stronger** → next time it fires more for this kind
  of picture.
* If a **wrong** neuron fired, the weights from the active inputs to it get
  **weaker** (can go negative = inhibitory) → it learns to stay quiet.
* Inputs that didn't fire don't change.

This is a version of the **delta rule** (also called the Widrow-Hoff or LMS
rule), the rule of the classic **perceptron**, applied to spike counts. It is
**supervised** learning: the network is told the right answer. It isn't
backpropagation (there's only one layer, so nothing has to be passed back) and
it isn't STDP (it uses counts, not spike timing). See the glossary for both.

### The exact steps in `CopyGroup.step()`

All copies of one encoding learn at the same time (see `CopyGroup` below),
so every array has an extra `copies` axis in front. For one copy it is:

```python
idx    = the next 32 pictures in this copy's shuffled order
spikes = encode(pictures)                        # (50, 32, inputs)
counts, peak = run_network(weights, spikes)       # (32, 8)
right += how many were guessed right              # for "live train"
wanted = zeros; wanted[picture, its shape] = goal
error  = (wanted − counts) / goal × 0.5           # (32, 8)
drive  = spikes summed over time                  # (32, inputs): how much each input fired
drive  = drive / drive.sum() × 60                 # every picture's drive adds up to 60
weights += lr × error.T @ drive / 32              # average over the batch
```

* **goal** (`wanted_spikes`) = `max(1, target_rate × 50)`: 25 spikes for most
  encodings, 15 for delta, 10 for rank, 1 for ttfs. Encodings that send few
  spikes can't make the output fire 25 times, so they get a lower goal.
* **error** is divided by the goal so it's between about −1 and 0.5 whatever
  the goal is (the `× 0.5` just halves it).
* **drive normalisation**: different encodings send very different amounts of
  input (306 vs 12 000 spikes). Scaling every picture's drive to the same
  total of 60 means **one learning rate (0.5) works for all 9 encodings**.
* `error.T @ drive` is matrix multiplication: for every (output, input) pair
  it adds up `error × drive` over the 32 pictures.

### The `Learner` class

One network: its weights, its order of pictures and its progress. The
learning itself is done by the `CopyGroup` it belongs to.

| part | what it is |
|---|---|
| `__init__` | makes the starting weights (random, see section 10), works out the goal |
| `w` | the `(8, inputs)` weights being learned, a tensor on the GPU (when there is one) |
| `weights` | the same weights as a NumPy array, for saving and pictures |
| `history` | one entry per finished epoch: `epoch, seconds, train, test, live_train` |
| `start_epoch()` | shuffles the training pictures (a new random order every epoch) |
| `epoch_done` | True when every picture of this epoch was used |
| `progress` | how far through the epoch, 0..1 |
| `live_train` | accuracy on this epoch's pictures, each measured *just before* learning from it |
| `finish_epoch(train, test)` | adds the measured accuracies to the history |
| `name` | `"rate #3"` (copy 3) or just `"rate"` with 1 copy |
| `run` | the saved run, once saved (so later saves overwrite the same folder) |

### The `CopyGroup` class: copies learning together

One network is a tiny job (32 pictures, 8 neurons). A graphics card spends
more time getting ready for a tiny job than doing it, so the copies of one
encoding are stacked and done in one go: weights `(copies, 8, inputs)`,
spikes `(50, copies, 32, inputs)`.

Even then a batch is hundreds of small GPU operations, and Python can't hand
them out as fast as the GPU finishes them. So on a GPU the first full batch is
recorded as a **CUDA graph** (`_record`): a recording of all that GPU work that
is then replayed with one command per batch. The recording always uses the same
tensors (the weights, every copy's order of pictures and the position in it,
`pos`, kept on the GPU), so each replay learns from the next batch; the random
numbers still change every time. The smaller last batch of an epoch, and the
CPU, run the normal way. `step()` also never waits for the GPU (except at the
end of an epoch), so Python already prepares the next group while the GPU
computes; the live score on screen can therefore be a few batches behind.

Speed with 36 networks on an RTX 3060 laptop GPU: one epoch went from about
33 s (NumPy on the CPU) to 1.8 s, and the GPU is busy most of the time.

The copies still share nothing but the work: each keeps its own weights (its
`Learner.w` is its slice of the stack), its own order of pictures and its own
live score. The spikes of all copies come from one random generator per
encoding. `seconds` in the history is each copy's share of the group's time.

| part | what it is |
|---|---|
| `make_groups(learners)` | puts the learners of each encoding into one `CopyGroup` |
| `step()` | every copy learns from its next batch (`CHUNK // BATCH` copies at a time, to fit in memory); returns how many pictures they used in all |
| `epoch_done` | True when every copy has used every picture of this epoch |

**Epoch** = one pass through all the training pictures. With 2000 pictures and
batches of 32, that's 63 weight changes (the last batch has only 16 pictures).

---

## 10. Copies (clones) and how they start differently

`COPIES` (asked at the start, default 4) says how many copies of **each**
encoding learn. With 4 copies that's 9 × 4 = **36 networks**.

The copies are the same network with the same settings and the same
pictures. They differ in:

1. **Starting weights**: every weight starts as a random number from a bell
   curve with spread `START_NOISE` (0.01): `rng.normal(0, 0.01, (8, inputs))`.
   With `START_NOISE = 0` all copies start with zero weights.
2. **Order of the pictures**: each copy shuffles differently every epoch.
3. **The random spikes** (for rate, burst, population, and the tie nudge in
   rank).

Each copy gets its own random generator:
`np.random.default_rng([master, e, c])`, with the master seed, encoding number
`e` (0–8) and copy number `c` (1, 2, ...). So copy 3 of `delta` is always the
same network if you run with the same settings again.

**Why copies?** One training run can be lucky or unlucky. If 10 copies of
`rate` end up between 49 % and 65 %, then a 3-point difference between two
encodings means nothing. Copies tell you how much of a result is the encoding
and how much is chance. The "How far apart the copies ended up" table (best
minus worst) shows exactly that.

---

## 11. Live training (`live.py`)

### The `Trainer`

The `Trainer` runs the learning in a **background thread** (a second line of
work in the same program), so the screen can keep updating while the
networks learn. Its loop:

```
until you press q (or the epoch limit is reached):
    every network: start_epoch()                    (shuffle)
    until every network finished the epoch:
        every network in turn: learn ONE batch      (round robin, so they move together)
    every network: test it, record the epoch, save it    ("testing")
    rewrite all_runs.csv / all_epochs.csv
after stopping:
    every network: final test on ALL training pictures, save with status "stopped"   ("saving")
```

* **Round robin**: network 1 learns a batch, then network 2, ..., then
  network 1 again. So all 36 are always at about the same place.
* **Stopping**: pressing `q` sets a flag (a `threading.Event`). The thread
  finishes the batch it's on, stops, and does the final save. If you stop in
  the middle of an epoch, the weight changes of that half epoch are kept, but
  the half epoch isn't counted in the history.
* The saved weights are the weights **at the moment you stopped**, not the
  weights of the best epoch.
* `epoch` = epochs that **every** network finished. `best()` = the network
  with the best latest test accuracy (the ★).
* `pictures` counts the pictures learned from by all networks together, for
  the "pictures/s" speed.
* `save(learner, final)` tests the network (section 12), adds its info
  (encoding, copy, settings, history, status, time) and saves it (section 13).

### The live screen (`dashboard`)

Redrawn 4 times a second (`screen.timeout(250)`):

```
 SNN live   9 encodings × 4 copies · 8 shapes
● learning   epoch 7  (no limit)   ·   3 m 12 s   ·   1,250 pictures/s

  network        epoch  this epoch          live train  test now            best test
› rate #1            6  ███████░░░░░  64%       75.9%   ██████▌░░  48.0%   52.0% (ep 4)  ★
  ...
Test accuracy of every rate copy after each epoch   (j/k chooses; ...)
 100% ┤
  ...   (chart)
q stop and save   j/k choose network   saved every 30 s: python snn_stats.py
```

| column | meaning |
|---|---|
| network | encoding and copy number (`rate #1`), coloured by copy number |
| epoch | epochs this network finished |
| this epoch | progress bar through the current epoch |
| live train | how often it's right on this epoch's pictures *before* learning from each one; a live, noisy estimate that moves while you watch |
| test now | test accuracy (new pictures) after the last epoch, coloured green / yellow / red |
| best test | its best test accuracy so far and in which epoch |
| ★ | the network with the best latest test accuracy |

The **status** shows `● starting`, `● learning`, `● testing` (after each
epoch), `■ stopping...`, `■ saving 12/36`, `■ done`. The **chart** shows the
test accuracy after each epoch of every copy of the chosen network's
encoding, the chosen one drawn on top in bold; `┄` is the random-guess line.
With 1 copy it also shows that network's train accuracy (dim). Keys: `j`/`k`
choose a network, `q` (or Esc, or Ctrl+C) stops and saves.

### Without a screen (`plain`)

If the output isn't a terminal (for example `python simple_snn.py -y > log.txt`),
it prints one line per network per epoch instead, and Ctrl+C stops and saves.

### `watch(trainer)`

Chooses the live screen or the plain mode, runs the training, and re-raises
any error from the thread after the screen has closed (so you see the real
error message).

---

## 12. Testing and measuring a network (`results.evaluate`)

After every epoch (and once more at the end) every network is tested. Testing
never changes the weights. The results are written to `results/` at most every
`SAVE_EVERY` (30) seconds while learning, because writing 36 networks takes
longer than an epoch on a GPU, and always when you stop.

| stat | how it's measured | what it tells you |
|---|---|---|
| `test_acc` | fraction of **test pictures** guessed right | **the real score**: how well it works on pictures it never learned from |
| `train_acc` | fraction of training pictures guessed right: after each epoch on the first 400 (`CHECK`), at the end on all of them | how well it learned the pictures it practised on |
| `chance` | 1 / 8 = 12.5 % | what random guessing would score |
| `confusion` | 8 × 8 table: row = real shape, column = guessed shape, counts of test pictures | which shapes get mixed up with which |
| `in_spikes` | average total input spikes per picture (first 50 test pictures) | how much input the encoding sends (for phase and direct it's the sum of the values) |
| `out_spikes` | average spikes of all 8 output neurons together per test picture | how active the output is |
| `winner_spikes` | average spikes of the neuron that won | how confident the answer is |
| `silent` | fraction of test pictures where **no** output neuron fired | how often the answer came only from the tie-break |

**Overfitting** (shown in the Summary) = train accuracy − test accuracy. A big
gap means the network memorised the training pictures instead of learning
what the shapes have in common.

Testing uses fresh random spikes, so testing the same weights twice can give
a slightly different number (for the random encodings).

---

## 13. Saving: folders, JSON and CSV files (`results.py`)

### One folder per network

```
results/
  20261122-222944_delta-5/        ← date-time _ encoding - copy number
      stats.json      everything, read by snn_stats.py
      weights.npz     the weights (NumPy file), used by --predict
      stats.csv       every single number, as name,value rows
      history.csv     epoch, train, test, live_train, seconds
      confusion.csv   the confusion table with shape names
      weights.csv     one row per output neuron (shape), one column per input
      weights.png     picture of the weights            (unless --no-plots)
      raster.png      one picture going through it      (unless --no-plots)
      predict.png     made by --predict
  all_runs.csv        one row per network, every training
  all_epochs.csv      one row per network per epoch, every training
```

* The id is the time the network was **first** saved. If a folder with that
  name already exists, `.2`, `.3`, ... is added.
* A network is saved **after every epoch** into the same folder
  (overwritten), with `"status": "learning"`, and finally with
  `"status": "stopped"`.
* Files are written to a temporary name first and then renamed
  (`os.replace`), so `snn_stats.py` never reads a half-written file.

### Every field in `stats.json`

| field | meaning |
|---|---|
| `test_acc`, `train_acc`, `chance`, `confusion`, `in_spikes`, `out_spikes`, `winner_spikes`, `silent` | see section 12 |
| `encoding`, `family`, `summary` | which encoding |
| `shapes` | the shape names, in label order |
| `time` | when the training started (`YYYY-MM-DD HH:MM`) |
| `seconds` | how long the whole training had been running when it was saved |
| `group` | id of the training it belongs to (all networks trained together share it) |
| `copy`, `copies` | copy number and how many copies of each encoding there were |
| `status` | `learning` or `stopped` |
| `history` | list of epochs: `epoch`, `seconds` (time this network spent learning in that epoch), `train`, `test`, `live_train` |
| `settings` | train, test, max_epochs, copies, start_noise, lr, steps, seed, size, decay, threshold, spike_budget, batch, epochs (finished), title |
| `id` | the folder name |
| `updated` | when it was last saved (seconds since 1970, Unix time) |

### The CSV files

**CSV** (comma-separated values) is plain text that every spreadsheet
(LibreOffice Calc, Excel, Google Sheets) and every programming language can
open.

* `stats.csv`: `name,value` rows: every single number of `stats.json`, plus
  every setting as `setting_<name>`.
* `history.csv`: columns `epoch,train,test,live_train,seconds`.
* `confusion.csv`: first row `real \ guessed,circle,ellipse,...`, then one
  row per real shape.
* `weights.csv`: `output neuron,input 0,input 1,...`, one row per shape. For
  population the inputs go pixel by pixel (4 per pixel); for delta first all
  ON inputs, then all OFF inputs.
* `all_runs.csv`: one row per network of every training, the same columns as
  `stats.csv` (rows are networks instead of names).
* `all_epochs.csv`: `id,encoding,copy,group,epoch,train,test,live_train,seconds`
  for every epoch of every network. Good for drawing your own charts.

The two `all_` files are rewritten after every epoch round and at the end,
so they're always up to date. `write_summary_csv` also writes the per-run CSV
files for older runs that don't have them yet.

### The other functions

* `save_run(stats, weights)`: writes the folder (new one, or the existing one
  if `stats` has an `id`).
* `load_runs()`: reads every `results/*/stats.json`, newest first, and adds
  `dir` (the folder path).
* `is_live(run)`: True if `status` is `learning` and it was saved in the last
  15 minutes (so a training that crashed doesn't look live forever).
* `group_of(run)`: the training it belongs to.
* `find_run(runs, key)`: the run whose id starts with `key`; otherwise the
  **best copy** of the newest training of encoding `key` (or of the newest
  run's encoding when there's no key).
* `load_weights(run)`: reads `weights.npz`.
* `flat`, `write_csv`, `write_run_csv`, `write_summary_csv`: the CSV writing.

---

## 14. Seeing the stats (`snn_stats.py`, `report.py`, `tui.py`)

### The browser (`python snn_stats.py`)

Three screens:

1. **List of runs**: every saved network, newest first: when, encoding,
   copy (`3/10`), epochs, test accuracy bar, `● live` if still learning, id.
2. **One run**, 6 tabs:
   * **Summary**: encoding, shapes, when and how long, copy number, live
     status, test / train / random-guess bars, overfitting, spikes, the 5
     biggest mix-ups.
   * **Learning**: a chart of train (cyan) and test (yellow) accuracy after
     each epoch, and a table with the best test epoch marked.
   * **Mix-ups**: the coloured confusion table.
   * **Shapes**: how often each shape is recognised, best first, and what
     it's most often mistaken for.
   * **Weights**: each output neuron's weights drawn in the terminal: blue =
     excites, red = calms, solid = strong, faint (`░▒▓`) = weak. Two pixel rows
     are averaged into one text row because characters are about twice as
     tall as wide.
   * **Settings**: every setting of the run, with a note, plus id and folder.
3. **Compare**: the best copy of the newest training of each encoding,
   best first: family, shapes, test bar, train, input spikes, when.

**Keys (vim style):**

| key | where | does |
|---|---|---|
| `j` / `k` | everywhere | down / up |
| `l` or Enter | list, compare | open |
| `h` / `l` | one run | previous / next tab |
| `1`–`6` | one run | jump to a tab |
| `n` / `N` | one run | next / previous run |
| `c` | list | compare encodings |
| `r` | everywhere | reload from disk |
| `q` | everywhere | back (on the list: quit) |
| `Q` | everywhere | quit |
| `h` | compare | back to the list |

Space also scrolls a page down in a run. While anything is learning, the
browser re-reads the results every second (otherwise every 10 seconds),
keeping your place.

Without a terminal, or with options, it prints instead:
`--list`, `--print [RUN]` (every tab of a run; `RUN` = id or encoding name),
`--compare`.

### The colours (`report.grade`)

An accuracy is coloured by how far it is from random guessing towards 100 %:

```
better = (accuracy − chance) / (1 − chance)
green  if better ≥ 0.75      (≥ 78 % with 8 shapes)
yellow if better ≥ 0.45      (≥ 52 %)
red    otherwise
```

In the confusion table: green = right, red = a big mix-up (15 % or more of
that row), yellow = a few, `·` = never. Overfitting: green under 5 points,
yellow under 15, red above.

### How the drawing works (`report.py`)

Every view is a **list of lines**, and a line is a list of `(text, style)`
pieces, e.g. `[("Test ", "bold"), ("62.5%", "green")]`. A style is any mix of
`red green yellow blue magenta cyan bold dim reverse`. The same lines can be:

* printed with colours: `to_text()` turns styles into **ANSI escape codes**
  (`\033[32m` = green ...); if the output isn't a terminal, or `NO_COLOR` is
  set, no codes are added;
* drawn on a full screen by `tui.Painter` (curses).

Helpers:

* `bar(fraction, width)`: `█████▌░░░░`. Full blocks plus one of 7
  **partial blocks** (`▏▎▍▌▋▊▉`, eighths of a character) for smooth bars.
* `chart_lines(series, chance)`: the line charts: `●` points, `·` lines in
  between, `┄` the random-guess line; long histories are squeezed to fit.
* `duration(s)`: `42 s`, `3 m 12 s`, `1 h 05 m`.
* `copy_label`, `live`, `mixups`, `latest_per_encoding`, `group_lines`,
  `compare_lines`, `runs_lines`, and one function per tab.
* `TABS`: the list of tabs `(title, function)`.

### `tui.py`

* sets `ESCDELAY = 25` so Esc reacts at once (curses normally waits a whole
  second to see whether Esc starts a longer key code);
* `Painter`: sets up the colour pairs (using the terminal's own background),
  turns styles into curses attributes and draws lines cut to the screen width.

**curses** is the standard library for full-screen terminal programs (it's
what makes `top` or `vim` work).

---

## 15. The PNG pictures (`plots.py`)

Made with **matplotlib** using the `Agg` back end (draws into files, needs no
window):

* **weights.png** (`plot_weights`): one 32 × 32 map per shape: blue pixels
  excite that neuron, red ones calm it. You can often *see* the shape: a
  ring for circle, corners for square.
* **raster.png** (`plot_raster`): the first test picture going through the
  network, in 4 panels: the picture; the **input spikes** (a **raster plot**:
  one dot per spike, time across, input neuron up); the **output spikes**
  with each neuron's count; the **membrane potential** of each output neuron
  over time with the threshold dashed.
* **predict.png**: the same for your own picture with `--predict`.

---

## 16. The command line (`simple_snn.py`)

### What happens when you run it

1. **Read the options** (`main`, `argparse`).
2. `--list-encodings` → print the table, stop. `--predict` → guess, stop.
3. **Ask the settings** (`ask_settings`): every setting not given as an
   option is asked; Enter keeps the default in [brackets]; wrong answers are
   asked again; `-y` or no keyboard (not a terminal) skips the questions.
   Then it shows e.g. `→ 36 networks (9 encodings × 4 copies) · until you press q`.
4. **Make the pictures** (`make_data`).
5. **Make every network** (`learn`): 9 encodings × copies `Learner`s, each
   with its own random generator, then `Trainer` (which puts the copies of
   each encoding into a `CopyGroup`) + `watch`.
6. After stopping: how long it learned, the **best copy of each encoding**,
   the table of **all networks** with **how far apart the copies ended up**.
7. Draw the PNGs for every network (skipped with `--no-plots`).
8. Tell you where everything is saved.

### The questions

| question | option | default | allowed |
|---|---|---|---|
| copies (clones) of each encoding | `--copies` | 4 | ≥ 1 |
| how differently the copies start | `--start-noise` | 0.01 | ≥ 0 |
| stop after how many epochs (0 = only when you press q) | `--epochs` | 0 | ≥ 0 |
| training pictures | `--train` | 2000 | ≥ 1 |
| test pictures | `--test` | 400 | ≥ 1 |
| learning rate | `--lr` | 0.5 | > 0 |
| time steps per picture | `--steps` | 50 | ≥ 1 |

Other options: `--shapes` (only some shapes), `--seed` (default `snn`),
`-y/--yes`, `--list-encodings`, `--predict IMAGE`, `--run RUN` (which saved
network `--predict` uses), `--no-plots`, `--help`.

### `--predict`

Loads the network (`find_run`: by default the best copy of the newest
training), turns your picture into darkness numbers, runs it and prints the
winner and a spike bar for every shape. Your picture should be a dark shape
on a light background; it's cut out and shrunk just like the training
pictures.

---

## 17. Every setting (`settings.py`)

| setting | value | meaning |
|---|---|---|
| `SIZE` | 32 | pictures are shrunk to 32 × 32 = 1024 pixels |
| `STEPS` | 50 | time steps each picture is shown for |
| `DECAY` | 0.9 | membrane leak: the potential keeps 90 % each step. Closer to 1 = longer memory |
| `THRESHOLD` | 1.0 | potential at which a neuron fires |
| `SPIKE_BUDGET` | 60.0 | spikes per step every picture sends (rate-type codes) |
| `ACTIVE` | 0.1 | ttfs and rank ignore pixels lighter than this |
| `TRAIN` | 2000 | training pictures |
| `TEST` | 400 | test pictures |
| `EPOCHS` | 0 | epoch limit; 0 = until you press q |
| `COPIES` | 4 | copies of each encoding |
| `START_NOISE` | 0.01 | spread of the random starting weights |
| `LR` | 0.5 | learning rate: how big each weight change is |
| `BATCH` | 32 | pictures per weight change |
| `SEED` | `"snn"` | seed for the pictures and spikes |
| `CHECK` | 400 | training pictures used to measure train accuracy after each epoch |
| `CHUNK` | 500 | pictures simulated at once (saves memory); while learning, `CHUNK // BATCH` copies at a time |
| `DEVICE` | `"auto"` | where the maths runs: `"auto"` = the GPU if PyTorch can use one, else the CPU; or `"cuda"` / `"cpu"` |
| `SAVE_EVERY` | 30 | while learning, write to `results/` at most every this many seconds (stopping always saves) |
| `RESULTS_DIR` | `results/` | where everything is saved |

Settings that belong to one encoding are in that encoding's file:
`BURST_PERIOD = 10` (burst.py), `PHASE_BITS = 8` (phase.py), `POP_NEURONS =
4`, `POP_CENTRES`, `POP_WIDTH` (population.py), `DELTA_THRESHOLD = 0.1`,
`DELTA_PATH` (delta.py), `GOLDEN` (regular.py).

---

## 18. Every file and function, one by one

| file | lines | functions and classes |
|---|---|---|
| `settings.py` | 44 | only constants (section 17) |
| `backend.py` | 64 | `DEVICE`, `describe`, `tensor`, `numpy`, `generator`, `rand`, `arange`: where the maths runs (GPU or CPU) and moving arrays there and back |
| `shape_seeds.py` | 303 | `splitmix64`, `rotl`, `Xoroshiro128pp` (`next_u64`, `random`, `uniform`, `randint`, `choice`), `parse_seed`, `child_seed`, `seed_name`, `polygon_points`, `rotated_box`, `make_shape`, `random_colour`, `render`, `main`, `next_number`, `open_file` |
| `data.py` | 51 | `image_to_darkness`, `load_picture`, `make_dataset` |
| `spike_encodings/common.py` | 32 | `Encoding`, `intensities` |
| `spike_encodings/__init__.py` | 44 | `ENCODINGS`, `encode`, `pixel_view`, `describe` |
| `spike_encodings/<name>.py` | 18–44 each | `encode` (and `fold` for population and delta), `ENCODING` |
| `network.py` | 73 | `run_network`, `score`, `predict`, `accuracy` |
| `learning.py` | 228 | `wanted_spikes`, `Learner`, `CopyGroup`, `make_groups` |
| `live.py` | 258 | `Trainer`, `status_line`, `table_lines`, `chart`, `dashboard`, `plain`, `watch` |
| `results.py` | 191 | `evaluate`, `save_run`, `is_live`, `group_of`, `flat`, `write_csv`, `write_run_csv`, `write_summary_csv`, `load_runs`, `find_run`, `load_weights` |
| `report.py` | 386 | `bar`, `grade`, `duration`, `copy_label`, `live`, `mixups`, `to_text`, `show`, `summary_lines`, `chart_lines`, `learning_lines`, `confusion_lines`, `shapes_lines`, `weights_lines`, `settings_lines`, `runs_lines`, `latest_per_encoding`, `group_lines`, `compare_lines`, `TABS` |
| `tui.py` | 58 | `Painter` (`attr`, `put`) |
| `plots.py` | 69 | `plot_weights`, `plot_raster` |
| `simple_snn.py` | 245 | `make_data`, `ask_settings`, `learn`, `run_predict`, `terminal_width`, `main` |
| `snn_stats.py` | 242 | `Browser` (`reload`, `content`, `draw`, `open_run`, `handle`, `loop`), `print_run`, `main` |
| `README.md` | | short instructions |
| `GUIDE.md` | | this guide |
| `.gitignore` | | tells git to ignore `results/` and `__pycache__/` |

`__pycache__/` folders hold Python's compiled versions of the files
(`.pyc`); Python makes them by itself to start faster, and they can always be
deleted.

### Smaller code details worth knowing

* **NumPy shapes**: arrays are written as `(steps, pictures, inputs)` =
  `(50, 32, 1024)` during learning. `@` is matrix multiplication, `.T`
  transposes, `[:, None, None]` adds dimensions so arrays **broadcast**
  (stretch to fit each other).
* `np.atleast_2d` lets functions take one picture or many.
* `float32` is used for spikes (half the memory of `float64`).
* `np.add.at(confusion, (real, guess), 1)` counts every (real, guess) pair.
* `namedtuple` makes the small `Encoding` record with named fields.
* `threading.Event` is a thread-safe on/off flag (the stop button).
* `os.replace` renames a file in one step (**atomic**), so no reader ever sees
  half of it.
* `-(-a // b)` is a trick for dividing and rounding **up**.

---

## 19. The results so far, and what they mean

Random guessing scores **12.5 %** (1 of 8). With 800 test pictures, a score
of 60 % has a measurement wobble of about ±1.7 points (**standard error**
`√(0.6 × 0.4 / 800)`), so differences of 1–2 points between single networks
mean nothing.

### Training A: the first comparison (1 network per encoding, 15 epochs)

2000 training pictures, 400 test, 15 epochs, 1 copy each, about 4 minutes.

| encoding | test | train | best epoch (test) | spikes in | output spikes | silent |
|---|---|---|---|---|---|---|
| delta | **80.7 %** | 98.2 % | 5 (84.3 %) | 6298 | 16.3 | 3 % |
| population | 78.5 % | 87.6 % | 14 (79.5 %) | 12 017 | 25.0 | 0 % |
| phase | 63.0 % | 79.4 % | 10 (64.2 %) | 3029 | 25.9 | 0 % |
| regular | 62.5 % | 81.7 % | 14 (63.5 %) | 2982 | 26.3 | 0 % |
| burst | 62.0 % | 78.3 % | 9 (64.2 %) | 2982 | 28.8 | 0 % |
| direct | 61.8 % | 81.5 % | 9 (65.0 %) | 2982 | 35.8 | 0 % |
| rank | 61.3 % | 73.3 % | 10 (63.5 %) | 306 | 9.9 | 0 % |
| rate | 56.5 % | 74.4 % | 11 (66.2 %) | 2969 | 31.6 | 0 % |
| ttfs | 46.8 % | 66.4 % | 11 (57.3 %) | 306 | 1.1 | 27 % |

### Training B: 4 copies of rate, 29 epochs

The rate copies ended at 62.7 %, 64.0 %, 65.2 % and 65.5 % (spread 2.8
points), with train accuracy 84–85 %. Their test accuracy went **up and
down** from epoch to epoch (e.g. 65 % → 53 % → 64 %) instead of rising
smoothly: the learning rate is big enough that each epoch shakes the weights
around a good spot instead of settling into it.

### Training C: the big one (9 encodings × 10 copies = 90 networks)

10 000 training pictures, 800 test, 2 epochs, about 24 minutes. Per encoding,
over its 10 copies:

| encoding | best | average | worst | spread | after epoch 1 → 2 (average) | train |
|---|---|---|---|---|---|---|
| delta | **85.1 %** | **77.5 %** | 70.8 % | 14.4 | 79.7 → 77.5 | 82.0 % |
| population | 79.2 % | 72.1 % | 63.4 % | 15.9 | 64.5 → 72.1 | 75.1 % |
| phase | 69.8 % | 64.7 % | 59.1 % | 10.6 | 63.2 → 64.7 | 67.8 % |
| rank | 64.5 % | 63.2 % | 61.6 % | **2.9** | 59.8 → 63.2 | 65.1 % |
| regular | 68.8 % | 63.1 % | 48.7 % | 20.0 | 58.2 → 63.1 | 67.3 % |
| burst | 66.9 % | 59.8 % | 53.4 % | 13.5 | 58.5 → 59.8 | 62.0 % |
| rate | 65.2 % | 58.6 % | 49.2 % | 16.0 | 53.2 → 58.6 | 61.4 % |
| direct | 61.0 % | 55.3 % | 47.2 % | 13.8 | 57.6 → 55.3 | 57.4 % |
| ttfs | 58.9 % | 55.2 % | 46.1 % | 12.8 | 54.0 → 55.2 | 59.3 % |

How often each shape was recognised (all 90 networks together):

| circle | ellipse | square | rectangle | triangle | pentagon | hexagon | star |
|---|---|---|---|---|---|---|---|
| 78 % | **31 %** | 68 % | **33 %** | 76 % | 68 % | 80 % | 72 % |

Biggest mix-ups (real → guessed, summed over all 90): rectangle → star,
rectangle → ellipse, ellipse → star, ellipse → square, ellipse → rectangle,
pentagon → square.

### What the results mean

1. **delta wins, population is second, in every training.** Both give the
   network information the others don't have. Delta only fires at **edges**,
   so a filled shape and an outlined shape look almost the same, which removes
   the hardest problem. Population also fires for **white** pixels, so the
   network can use "there is nothing here" as evidence too.
2. **The plain rate-type codes (rate, regular, burst, phase, direct) are all
   close (55–65 %).** The differences between them are about as big as the
   differences between copies of the same encoding, so you can't really rank
   them. Randomness in the spikes (rate) costs a few points compared with no
   randomness (regular, phase).
3. **direct is not better than the spike codes.** Feeding in the exact
   numbers doesn't help this one-layer network, so turning pictures into spikes
   loses very little here.
4. **ttfs is last.** Each pixel sends one spike and the output neurons fire
   only about once (output spikes ≈ 1.1), so in about a quarter of the
   pictures *no* neuron fires and the tie-break decides. The **timing**
   information that ttfs carries is lost, because this network only counts
   spikes. A network that reacted to *which neuron fired first* would do
   better with ttfs.
5. **rank is the most consistent** (copies only 2.9 points apart): one spike
   per pixel in a fixed order gives very little randomness.
6. **Copies matter.** Copies of the same encoding ended up to 20 points
   apart (regular: 48.7 % to 68.8 %), just from different starting weights,
   picture order and spikes. **Always compare averages over copies, not single
   networks.**
7. **delta and direct got worse from epoch 1 to 2**, and Training B jumped
   around. The learning rate (0.5) is on the large side, and the saved weights
   are the *last* ones, not the best ones. A smaller learning rate, or a
   learning rate that shrinks over time, would probably give higher and steadier
   results.
8. **Ellipse and rectangle are the hardest shapes.** They are stretched
   circles and squares, they can point in any direction, and after cutting out
   a square box a long thin one fills only a strip of it. One layer of
   weights can't recognise a long thin thing at *every* angle with a single
   template.
9. **More pictures helped**: rank, phase and regular did a bit better with
   10 000 pictures (Training C) than with 2000 pictures × 15 epochs
   (Training A).
10. **Overfitting** is clear in Training A (delta: 98 % train vs 81 % test)
    and small in Training C (2 epochs on 10 000 pictures: train and test
    within a few points).

---

## 20. Limits of this project, and ideas

* **One layer only**: it's a "template matcher": every shape gets one
  picture of weights. Rotated, stretched shapes need several templates (a
  hidden layer).
* **Only spike counts are used**: the timing inside the 50 steps is ignored
  by the answer, which hurts ttfs and rank.
* **The last weights are saved**, not the best epoch's.
* **Fixed learning rate**; no lowering over time.
* **No refractory period**, no synaptic delays, no adaptation (see the glossary).

Ideas you could try: a smaller `LR` (e.g. 0.1) with many epochs; more
`STEPS`; a different `DECAY`; only the hard shapes with
`--shapes ellipse rectangle circle square`; a "first spike wins" answer for
ttfs; a hidden layer; saving the best epoch's weights.

---

## 21. Glossary: terms used in this project

**Accuracy**: the fraction of pictures guessed right.

**Action potential**: the biological name for a spike.

**Analog**: a continuous value (any number), the opposite of all-or-nothing
spikes. The `direct` encoding is analog.

**ANSI escape code**: invisible characters that tell a terminal to change
colour or style.

**argmax**: "which position has the biggest value": picks the winning neuron.

**Array**: a grid of numbers (NumPy's main object).

**Atomic write**: writing a file so that readers see either the old or the
new version, never half.

**Background thread**: see *thread*.

**Balanced classes**: every shape appears equally often in the data.

**Baseline**: a simple version to compare against (`direct`).

**Batch**: the 32 pictures learned from before each weight change; also
simulating many pictures at once.

**Bell curve / Gaussian**: the curve `exp(−x² / 2σ²)`, highest in the middle,
falling off on both sides; used for population tuning curves and for the
random starting weights (normal distribution).

**Bias (statistics)**: some results coming up more often than they should.
`randint` avoids it.

**Bit**: a binary digit, 0 or 1. Phase coding sends 8 bits.

**BOX filter**: shrinking a picture by averaging all the pixels each new pixel covers.

**Broadcasting**: NumPy stretching arrays of different shapes so they can be
combined.

**Burst**: several spikes right after each other.

**Chance level**: the accuracy of random guessing (1/8 = 12.5 %).

**Channel**: one input neuron of a pixel (population has 4 channels per pixel,
delta 2).

**Child seed / master seed**: one seed for a whole set, a seed made from it
for each picture.

**Class / label**: the right answer (which shape), as a number 0–7.

**Confusion matrix**: table of real shape (rows) vs guessed shape (columns).

**Copy / clone**: another network with the same encoding and settings but a
different random start.

**CSV**: comma-separated values, a plain-text table.

**curses**: the library for full-screen terminal programs.

**Current (input)**: a steady push into a neuron every step, instead of spikes.

**Darkness**: 0 = white, 1 = black, for each pixel.

**Decay / leak**: the potential shrinking every step (`× 0.9`).

**Delta rule**: change each weight by learning rate × error × input. The rule
used here.

**Deterministic**: no randomness: the same input always gives the same output.

**Drive**: how much each input fired during a picture, used in the learning
rule.

**DVS / event camera**: a camera whose pixels only report changes; the idea
behind the `delta` encoding.

**Encoding**: the way of turning a picture into spikes.

**Epoch**: one pass through all training pictures.

**Error**: wanted spikes minus actual spikes (scaled).

**Excitatory / inhibitory**: a positive weight pushes a neuron towards firing;
a negative one holds it back.

**Fold**: turning several weights per pixel back into one for pictures.

**Generalisation**: doing well on new pictures, not only on practised ones.

**Golden ratio**: 0.618…, used to spread starting points evenly.

**Graded spike**: a spike with a size other than 1 (phase coding).

**Group**: all networks trained together in one run of `simple_snn.py`.

**Hash (SHA-256)**: a function that turns any text into a scrambled
fixed-size number.

**History**: the list of per-epoch results of a network.

**Intensity**: darkness scaled to the spike budget; a firing chance per step.

**Input neuron**: a neuron that sends the encoded picture to the network.

**Integrate-and-fire**: add up the input, fire at a threshold.

**Latency coding**: information in *when* the first spike comes (ttfs).

**Layer**: a group of neurons at the same stage. This network has one layer
of weights.

**Learning rate (lr)**: how big each weight change is.

**LIF (leaky integrate-and-fire)**: the neuron model used here.

**Live train accuracy**: accuracy on each training batch measured just before
learning from it.

**Matrix multiplication (`@`)**: combining a grid of inputs with a grid of
weights so every output gets the weighted sum of every input.

**Membrane potential (v)**: a neuron's voltage, here a number that rises with
input and resets after a spike.

**namedtuple**: a small fixed record with named fields.

**Neuron**: a brain cell; here, a simulated unit with a potential.

**Normalisation**: scaling numbers to a common total or range (spike budget,
drive).

**NumPy**: the Python library for fast arrays of numbers.

**ON / OFF neurons**: neurons for "got darker" and "got lighter" (delta).

**One-layer / single-layer network**: inputs connect straight to the outputs.

**Output neuron**: one of the 8 neurons whose spikes give the answer.

**Overfitting**: learning the training pictures by heart instead of the general
idea; train accuracy much higher than test accuracy.

**Peak potential**: the highest potential a neuron reached, used for tie-breaks.

**Perceptron**: the classic one-layer learning machine; this network is a
spiking version of one.

**Phase**: position of a step inside a repeating cycle (phase coding: 8-step
cycles).

**Pillow (PIL)**: the Python library for pictures.

**Poisson process**: events (spikes) happening at random with a fixed average
rate; how `rate` coding fires.

**Population coding**: several neurons with different preferences together
represent one value.

**Pseudo-random generator (PRNG)**: an algorithm that makes random-looking
numbers from a seed (Xoroshiro128++, NumPy's `default_rng`).

**Rank order coding**: information in the order in which neurons fire.

**Raster plot**: a picture with one dot per spike (time across, neuron up).

**Rate coding**: information in how many spikes come per unit of time.

**Readout**: how the answer is read from the network (most spikes + tie-break).

**Rejection sampling**: throwing away random numbers that would cause bias
and drawing again.

**Reproducible**: the same settings give the same result every time.

**Reset**: setting the potential back to 0 after a spike.

**Round robin**: everyone takes a turn in order, again and again.

**Run**: one saved network (one folder in `results/`).

**Score**: spike count + tie-break, used to choose the answer.

**Seed**: the starting number of a random generator.

**Silent**: no output neuron fired for a picture.

**SNN (spiking neural network)**: a neural network whose neurons communicate
with spikes in time.

**Spike**: an all-or-nothing event at one time step.

**Spike budget**: the fixed number of spikes per step every picture sends (60).

**Spike train**: the sequence of spikes of one neuron over time.

**SplitMix64**: a fast function that scrambles 64-bit numbers.

**Spread (copies)**: best minus worst test accuracy of the copies of an encoding.

**Standard error**: how much a measured accuracy can wobble just from which
test pictures there happened to be.

**Start noise**: the size of the random starting weights.

**Supervised learning**: learning from examples with the right answers given.

**Synapse**: a connection between two neurons; its strength is the weight.

**Target rate / goal**: how many spikes the right output neuron should fire
while learning.

**Temporal coding**: information in spike *timing* (phase, ttfs, rank).

**Test set**: pictures never used for learning, only for measuring.

**Thread**: a separate line of work running at the same time in one program.

**Threshold**: the potential at which a neuron fires (1.0).

**Tie-break**: the rule for choosing between neurons with the same spike count.

**Time step**: one tick of the simulation (50 per picture).

**Training set**: the pictures the network learns from.

**TTFS (time to first spike)**: one spike per pixel, sooner when darker.

**Tuning curve**: how strongly a neuron responds to each input value.

**Unix time**: seconds since 1 January 1970, how `updated` is stored.

**Vim keys**: `h j k l` for left, down, up, right, as in the vim editor.

**Weight**: the strength of a connection; what learning changes.

**Weight map**: a picture of one output neuron's weights (blue/red).

**Xoroshiro128++**: the random generator used to draw the shapes.

---

## 22. Glossary: terms NOT used in this project

These are common in neural networks and SNNs but are **not** in this
project, so you know what they are when you meet them.

**Activation function (ReLU, sigmoid)**: in normal neural networks, the
function that turns a neuron's sum into its output. Spiking neurons use the
threshold and reset instead.

**Adam, SGD with momentum**: smarter ways of changing the weights that remember
past changes. Here there's only the plain update.

**Adaptive threshold / spike-frequency adaptation**: the threshold goes up
after each spike so a neuron gets tired. Not modelled.

**Axon, dendrite, soma**: the parts of a real neuron (output wire, input
branches, cell body). Not modelled separately.

**Backpropagation**: the method that trains deep networks by sending the error
backwards through every layer. Not needed with one layer.

**Bias (neuron)**: an extra constant input to each neuron. There is none.

**BPTT (backpropagation through time)**: backpropagation unrolled over time
steps, used to train recurrent SNNs.

**Conductance-based synapse**: a synapse whose effect depends on the voltage.
Here a spike simply adds its weight (a **current-based** idea).

**Convolution / CNN**: sliding the same small set of weights over the whole
picture so a shape is found anywhere. Not used; the cropping in `data.py`
replaces it.

**Cross-entropy / softmax**: the usual loss and output for classification in
normal networks. Here the error is wanted minus actual spikes.

**Data augmentation**: making extra training pictures by rotating, flipping
or shifting. Not used (the random shapes already vary a lot).

**Deep learning / hidden layer**: networks with layers between input and
output. Not used: this is one layer.

**Dropout**: randomly switching off neurons during learning to reduce
overfitting.

**Early stopping**: stopping and keeping the weights of the best test epoch.
Not done; you stop by hand and the last weights are kept.

**Event-driven simulation**: computing only when spikes happen instead of every
step. Here every step is computed.

**GPU**: a graphics card used to train networks fast. Here the spikes, the
neurons and the learning run on it through PyTorch (CUDA, NVIDIA cards only)
when there is one, else on the CPU. See `backend.py`.

**Hebbian learning**: "neurons that fire together wire together": learning
without a teacher.

**Hodgkin-Huxley model**: a detailed model of a real neuron's voltage and ion
channels. Far more detailed than LIF.

**Homeostasis**: neurons keeping their own activity in a healthy range.

**Hyperparameter search**: trying many settings automatically to find the
best. Here you choose them yourself at the start.

**Izhikevich model**: a simple model that can make many real firing patterns
(bursting, chattering...).

**Lateral inhibition / winner-take-all circuit**: output neurons inhibiting
each other so only one fires. Here the answer is chosen by counting instead.

**Learning-rate schedule / decay**: making the learning rate smaller over
time. Not used (see results point 7).

**Loss function**: a single number measuring how wrong the network is. There
is no explicit loss here, only the error per neuron.

**Membrane time constant (τ)**: the leak written as time; `DECAY = 0.9`
equals τ ≈ 9.5 steps (`DECAY = e^(−1/τ)`).

**Neuromorphic hardware (Intel Loihi, SpiNNaker, IBM TrueNorth)**: chips built
to run spiking networks with very little power. This project is a simulation
on a normal computer.

**Neurotransmitter**: the chemical a real synapse uses to pass a spike on.

**Recurrent connections**: neurons connected back to themselves or to each
other. Not used (signals only go forwards).

**Refractory period**: a short time after a spike when a neuron can't fire
again. Not modelled here: a neuron can fire every step.

**Regularisation (L1/L2, weight decay)**: pulling weights towards zero to
reduce overfitting. Not used.

**Reinforcement learning**: learning from rewards instead of right answers.

**Reset by subtraction**: after a spike, subtract the threshold instead of
setting to 0 (keeps the extra). Here it's reset to zero.

**Spike-timing-dependent plasticity (STDP)**: the brain's learning rule that
strengthens a synapse if the input fires just *before* the output and weakens
it if just *after*. Unsupervised and timing-based; not used here.

**Surrogate gradient**: a trick that allows backpropagation through spikes
(which normally have no gradient) by pretending the threshold is smooth.
The usual way to train deep SNNs.

**Synaptic delay**: the time a spike takes to travel to the next neuron. Here
it arrives in the same step.

**Synaptic plasticity**: synapses changing strength; learning in the brain.
Here it's the weight update.

**Transfer learning / pre-training**: starting from weights learned on another
task. Here every network starts from small random weights.

**Unsupervised learning**: learning without right answers (for example STDP).

**Validation set**: a third set of pictures for choosing settings, so the test
set stays completely unseen. Here there are only a training and a test set.

**Weight sharing**: the same weights used in many places (as in convolution).
Not used.
