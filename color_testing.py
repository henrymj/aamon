import numpy as np
from psychopy import core, gui, visual
from psychopy.hardware import keyboard
from psychopy.visual.elementarray import ElementArrayStim

from aamon.color_utils import (
    COLOR_ANGLE_CONVERTERS,
    ColorConverter,
)
from wm_obfi_task import (
    CIELAB_A,
    CIELAB_B,
    CIELAB_L,
    CIELAB_RADIUS,
    COLOR_CHANGE,
    COLOR_JITTER,
    COLOR_VALUES,
    SCREEN_SIZE_PIXELS,
    STIM_SIZE,
    STIM_SIZE_UNITS,
    WINDOW_BACKGROUND_RGB,
    choose_bounded_change,
)

NEW_COLOR_KEY = "1"
NEW_CHANGE_KEY = "2"
NEW_PARAM_KEY = "3"

angle_vec = np.arange(0, 360)

# modifiable list of color converters to allow for reordering in the dialog box
color_converters = list(COLOR_ANGLE_CONVERTERS)

if STIM_SIZE_UNITS == "pix":
    wheel_size = 10
    wheel_offset = 20
elif STIM_SIZE_UNITS == "height":
    wheel_size = 0.01
    wheel_offset = 0.02

fields = {
    "Color conversion": list(color_converters),
    "CIELAB_L": CIELAB_L,
    "CIELAB_A": CIELAB_A,
    "CIELAB_B": CIELAB_B,
    "CIELAB_RADIUS": CIELAB_RADIUS,
    "RED": COLOR_VALUES[0],
    "GREEN": COLOR_VALUES[1],
    "JITTER": COLOR_JITTER,
    "CHANGE SIZE": COLOR_CHANGE,
    "background (r,g,b)": ",".join(str(c) for c in WINDOW_BACKGROUND_RGB),
}
dialog = gui.DlgFromDict(fields, title="ObFi", sortKeys=False)

if not dialog.OK:
    print("Final parameters:", fields)
    core.quit()

win = visual.Window(
    fullscr=True,
    screen=1,
    monitor="testMonitor",
    size=SCREEN_SIZE_PIXELS,
    units=STIM_SIZE_UNITS,
    color=[float(c) for c in fields["background (r,g,b)"].split(",")],
    waitBlanking=True,
    useRetina=True,
)
win.mouseVisible = False

angle_to_rgb = COLOR_ANGLE_CONVERTERS[fields["Color conversion"]]
converter = ColorConverter(
    angle_to_rgb,
    CIELAB_L=fields["CIELAB_L"],
    CIELAB_A=fields["CIELAB_A"],
    CIELAB_B=fields["CIELAB_B"],
    CIELAB_RADIUS=fields["CIELAB_RADIUS"],
)

curr_color = np.random.choice([fields["RED"], fields["GREEN"]], size=1)[0]
curr_color_jitter = np.random.uniform(-fields["JITTER"], fields["JITTER"] + 1, size=1)[
    0
]
curr_angle = (curr_color + curr_color_jitter) % 360
curr_rgb = converter([curr_angle])[0]

rng = np.random.default_rng(42)  # fixed seed for reproducibility

while True:
    visual.Circle(
        win,
        radius=STIM_SIZE / 2,
        fillColor=curr_rgb,
        lineWidth=5,
        lineColor="black",
        units=STIM_SIZE_UNITS,
        edges=128,
        autoLog=False,
    ).draw()

    # draw a cirlce of tiny dots around the edge of the stimulus circle to show the color wheel
    angles_rgb = converter(angle_vec)
    xs = np.cos(np.radians(angle_vec)) * (STIM_SIZE + wheel_offset) / 2
    ys = np.sin(np.radians(angle_vec)) * (STIM_SIZE + wheel_offset) / 2
    ElementArrayStim(
        win,
        nElements=len(angle_vec),
        xys=np.column_stack((xs, ys)),
        sizes=wheel_size,
        elementTex=None,
        elementMask="circle",
        colors=angles_rgb,
        units=STIM_SIZE_UNITS,
        autoLog=False,
    ).draw()

    win.flip()

    kb = keyboard.Keyboard()

    if kb.getKeys(keyList=[NEW_COLOR_KEY], waitRelease=True):
        if curr_color == fields["RED"]:
            curr_color = fields["GREEN"]
        else:
            curr_color = fields["RED"]
        curr_color_jitter = np.random.uniform(
            -fields["JITTER"], fields["JITTER"] + 1, size=1
        )[0]
        curr_angle = (curr_color + curr_color_jitter) % 360
        curr_rgb = converter([curr_angle])[0]

    if kb.getKeys(keyList=[NEW_CHANGE_KEY], waitRelease=True):
        curr_angle = choose_bounded_change(
            curr_angle,
            curr_color,
            fields["JITTER"],
            fields["CHANGE SIZE"],
            rng,
        )
        curr_rgb = converter([curr_angle])[0]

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
        angle_to_rgb = COLOR_ANGLE_CONVERTERS[fields["Color conversion"]]
        converter = ColorConverter(
            angle_to_rgb,
            CIELAB_L=fields["CIELAB_L"],
            CIELAB_A=fields["CIELAB_A"],
            CIELAB_B=fields["CIELAB_B"],
            CIELAB_RADIUS=fields["CIELAB_RADIUS"],
        )

        win = visual.Window(
            fullscr=True,
            screen=1,
            monitor="scanner",
            size=SCREEN_SIZE_PIXELS,
            units=STIM_SIZE_UNITS,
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
