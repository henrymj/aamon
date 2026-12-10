Codebase for an fMRI working memory experiment, written by Henry Jones (with lots of help in places from AI agents).

Written in Python using PsychoPy.

# SETUP
To most easily use the repo, I recommend using [uv](https://docs.astral.sh/uv/) as your package/environment manager.

once uv is installed, running the code _should be_ straightforward using the terminal:

```
git clone https://github.com/henrymj/aamon  # download the repo
cd aamon  # enter the repo
uv sync  # set up the virtual environment
```
And then:
```
uv run {script}.py  # run your script of interest
```

# MAIN FILES
There are 3 main scripts for running the task:

## 1. `wm_obfi_task.py`
This is the main experiment code. It contains the parameters that define the timing and stimulus details, and the main functions for running the code. The parameters have been set for an fMRI experiment and the display of the stimuli on the projector.

Running this code asks for the following inputs via a GUI dialog box:
 - subject number
 - run number (defaults to 1, but can be changed if relaunching the script for some reason)
 - date
 - stimulus type (default = "Ellipse"; see below)
 - color conversion implementation (default = "Schurgin", from Schurgin et al., 2020; see below)

## 2. `practice_wm_obfi_task.py`
This is the practice code. It inherits almost all of its functions and parameters from `wm_obfi_task.py`, but has its own delay and ITI timing parameters, and different color implementation code, to allow for a fast practice and stimulus displays on a dimmer laptop computer. That said, it should be compatible with scanner inputs as well.

Running this code asks for the following inputs:
 - subject number
 - date
 - stimulus type (default = "Ellipse"; see below)
 - color conversion implementation (default = "Schurgin", from Schurgin et al., 2020; see below)

## 3. `color_testing.py`
Code to quickly examine the colors used in the task. Like the practice script, it inherits its parameters from `wm_obfi_task.py`, and uses those as the baseline for displaying different color wheels. 

Running this code asks for many inputs setting details of the color wheel. After entering in your parameters, a screen displays a colored circle taking up the area that the stimuli in the task will, along with a color wheel.

Press '1' to randomly select a different color from the range of possible options used in the task.
Press '2' to back out back to the GUI to change parameters
Press 'ESC' to end the script and print out the final parameter values.


# SUPPORT FILES
Different supporting functions have been broken into distinct utility scripts to keep the code readable.
These are placed in `src/aamon/`. (sorry for the naming, that's a quirk of `uv` organizing repos like packages.)  
Important scripts are the following:
 - `schedule_utils.py` handles balancing the different trial types and runs to maximize efficiency in the scanner
 - `color_utils.py` includes multiple implementations for generating a (roughly) isoluminant color wheel. The default option is a translation of the code used in Schurgin et al., (2020) from Matlab into Python. There are also different implementations using built in PsychoPy functions with different transfer functions. If you know the gamma functions for your display, you can use something better than any of these.

 Like the color wheel implementations, this code also has multiple possible implementations of the 4 stimulus types in this task: 1) colors, 2) orientations, 3) conjunctions, and 4) placeholders. These are located in `src/aamon/stimuli/`.
 The main files are as follows:
  - `_common.py` shared code across implementations, including the fixation.
  - `ellipses.py` the default option, which presents circles or ellipses (ovals) to have clear feature binding.

There are 3 other implementations,`circle_lines`, `color_rings.py`, and `nested_rings.py`. They are mostly complete, but would need to be double checked before using.

