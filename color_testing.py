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
    STIMULUS_SIZE_DEGREES,
    COLOR_VALUES,
    COLOR_JITTER,
    VIEWING_DISTANCE_CENTIMETERS,
    MONITOR_WIDTH_CENTIMETERS,
    SCREEN_SIZE_PIXELS,
    WINDOW_BACKGROUND_RGB,
)


NEW_STIM_KEY = "1"
NEW_PARAM_KEY = "2"

angle_vec = np.arange(0, 360)


def make_monitor(width, distance, pixels) -> monitors.Monitor:
    monitor = monitors.Monitor("")
    monitor.setWidth(width)
    monitor.setDistance(distance)
    scalar = 2 if sys.platform == "darwin" else 1
    monitor.setSizePix([int(pixel * scalar) for pixel in pixels])
    return monitor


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
stim_size = STIMULUS_SIZE_DEGREES
monitor_width = MONITOR_WIDTH_CENTIMETERS
viewing_distance = VIEWING_DISTANCE_CENTIMETERS
pixels = SCREEN_SIZE_PIXELS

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
    "Stimulus size (deg)": stim_size,
    "Monitor width (cm)": monitor_width,
    "Monitor distance (cm)": viewing_distance,
    "Pixels (x,y)": ",".join(str(p) for p in pixels),
}
dialog = gui.DlgFromDict(fields, title="ObFi", sortKeys=False)

if not dialog.OK:
    print("Final parameters:", fields)
    core.quit()

win = visual.Window(
    fullscr=True,
    monitor=make_monitor(
        fields["Monitor width (cm)"],
        fields["Monitor distance (cm)"],
        [int(p) for p in fields["Pixels (x,y)"].split(",")],
    ),
    size=[int(p) for p in fields["Pixels (x,y)"].split(",")],
    units="deg",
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
curr_rgb = converter([curr_angle])[0]

while True:
    visual.Circle(
        win,
        radius=fields["Stimulus size (deg)"] / 2,
        fillColor=curr_rgb,
        lineWidth=5,
        lineColor="black",
        units="deg",
        edges=128,
        autoLog=False,
    ).draw()

    # draw a cirlce of tiny dots around the edge of the stimulus circle to show the color wheel
    angles_rgb = converter(angle_vec)
    xs = np.cos(np.radians(angle_vec)) * (fields["Stimulus size (deg)"] + 1) / 2
    ys = np.sin(np.radians(angle_vec)) * (fields["Stimulus size (deg)"] + 1) / 2
    ElementArrayStim(
        win,
        nElements=len(angle_vec),
        xys=np.column_stack((xs, ys)),
        sizes=0.1,
        elementTex=None,
        elementMask="circle",
        colors=angles_rgb,
        units="deg",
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
        curr_rgb = converter([curr_angle])[0]

    elif kb.getKeys(keyList=[NEW_PARAM_KEY], waitRelease=True):
        win.close()

        dialog = gui.DlgFromDict(fields, title="ObFi", sortKeys=False)

        win = visual.Window(
            fullscr=True,
            monitor=make_monitor(
                fields["Monitor width (cm)"],
                fields["Monitor distance (cm)"],
                [int(p) for p in fields["Pixels (x,y)"].split(",")],
            ),
            size=[int(p) for p in fields["Pixels (x,y)"].split(",")],
            units="deg",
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
