import numpy as np
import pandas as pd
import sys
from psychopy import core, gui, monitors, visual
from psychopy.hardware import keyboard
from psychopy.visual.elementarray import ElementArrayStim

from aamon.color_utils import (
    COLOR_CONVERTERS,
    AngleToRgb,
    CIELAB_L,
    CIELAB_A,
    CIELAB_B,
    CIELAB_RADIUS,
)

from wm_obfi_task import (
    COLOR_VALUES,
    COLOR_JITTER,
    STIM_SIZE_PIX,
    SCREEN_SIZE_PIXELS,
    WINDOW_BACKGROUND_RGB,
)


NEW_STIM_KEY = "1"
NEW_PARAM_KEY = "2"

angle_vec = np.arange(0, 360)


# set up modifiable parameters for the loop
color_converters = list(COLOR_CONVERTERS)
cielab_l = CIELAB_L
cielab_a = CIELAB_A
cielab_b = CIELAB_B
cielab_radius = CIELAB_RADIUS
red = COLOR_VALUES[0]
green = COLOR_VALUES[1]
jitter = COLOR_JITTER
background = WINDOW_BACKGROUND_RGB
stim_size = STIM_SIZE_PIX

fields = {
    "Color conversion": color_converters,
    "CIELAB_L": cielab_l,
    "CIELAB_A": cielab_a,
    "CIELAB_B": cielab_b,
    "CIELAB_RADIUS": cielab_radius,
    "RED": red,
    "GREEN": green,
    "JITTER": jitter,
    "background (r,g,b)": ",".join(str(c) for c in background),
}
dialog = gui.DlgFromDict(fields, title="ObFi", sortKeys=False)

if not dialog.OK:
    print("Final parameters:", fields)
    core.quit()

win = visual.Window(
    fullscr=True,
    monitor="testMonitor",
    size=SCREEN_SIZE_PIXELS,
    units="pix",
    color=[float(c) for c in fields["background (r,g,b)"].split(",")],
    waitBlanking=True,
    useRetina=True,
)
win.mouseVisible = False

converter = COLOR_CONVERTERS[fields["Color conversion"]]

curr_color = np.random.choice([fields["RED"], fields["GREEN"]], size=1)[0]
curr_color_jitter = np.random.uniform(-fields["JITTER"], fields["JITTER"] + 1, size=1)[
    0
]
curr_angle = (curr_color + curr_color_jitter) % 360
curr_rgb = converter(
    [curr_angle],
    CIELAB_L=fields["CIELAB_L"],
    CIELAB_A=fields["CIELAB_A"],
    CIELAB_B=fields["CIELAB_B"],
)[0]

while True:
    visual.Circle(
        win,
        radius=stim_size / 2,
        fillColor=curr_rgb,
        lineWidth=5,
        lineColor="black",
        units="pix",
        edges=128,
        autoLog=False,
    ).draw()

    # draw a cirlce of tiny dots around the edge of the stimulus circle to show the color wheel
    angles_rgb = converter(
        angle_vec,
        CIELAB_L=fields["CIELAB_L"],
        CIELAB_A=fields["CIELAB_A"],
        CIELAB_B=fields["CIELAB_B"],
    )
    xs = np.cos(np.radians(angle_vec)) * (stim_size + 20) / 2
    ys = np.sin(np.radians(angle_vec)) * (stim_size + 20) / 2
    ElementArrayStim(
        win,
        nElements=len(angle_vec),
        xys=np.column_stack((xs, ys)),
        sizes=10,
        elementTex=None,
        elementMask="circle",
        colors=angles_rgb,
        units="pix",
        autoLog=False,
    ).draw()

    win.flip()

    kb = keyboard.Keyboard()

    if kb.getKeys(keyList=[NEW_STIM_KEY], waitRelease=True):
        curr_color = np.random.choice([fields["RED"], fields["GREEN"]], size=1)[0]
        curr_color_jitter = np.random.uniform(
            -fields["JITTER"], fields["JITTER"] + 1, size=1
        )[0]
        curr_angle = (curr_color + curr_color_jitter) % 360
        curr_rgb = converter(
            [curr_angle],
            CIELAB_L=fields["CIELAB_L"],
            CIELAB_A=fields["CIELAB_A"],
            CIELAB_B=fields["CIELAB_B"],
        )[0]

    elif kb.getKeys(keyList=[NEW_PARAM_KEY], waitRelease=True):
        curr_converter = fields["Color conversion"]
        color_converters.remove(curr_converter)
        color_converters.insert(
            0, curr_converter
        )  # move the current converter to the front of the list so it is selected by default in the dialog
        fields["Color conversion"] = color_converters

        win.close()
        # update the parameters
        dialog = gui.DlgFromDict(fields, title="ObFi", sortKeys=False)
        converter = COLOR_CONVERTERS[fields["Color conversion"]]

        win = visual.Window(
            fullscr=True,
            monitor="scanner",
            size=SCREEN_SIZE_PIXELS,
            units="pix",
            color=[float(c) for c in fields["background (r,g,b)"].split(",")],
            waitBlanking=True,
            useRetina=True,
        )
        win.mouseVisible = False

    elif kb.getKeys(keyList=["escape"], waitRelease=True):
        win.mouseVisible = True
        win.close()
        print("Final parameters:", fields)
        core.quit()
