# What this file is for:
#   Turning a raw 96x96 CarRacing frame into the 64x64 frame that the VAE sees.
# Which official file it ports:
#   Port of WorldModelsExperiments/carracing/env.py, function _process_frame (lines 11-15).
# Which scripts use it:
#   envs/carracing/base.py (process_frame, for all our training) and
#   tests/test_port.py (process_frame_official, only for checking the official weights).

# numpy handles arrays of numbers.
import numpy as np
# PIL (pillow) resizes images.
from PIL import Image

# Official: env.py lines 8-9 — the processed frame is 64 pixels wide and 64 pixels high.
SCREEN_SIZE = 64
# Official: env.py line 12 — only rows 0..83 are kept, which removes the dashboard at the bottom.
CROP_ROWS = 84


# What it does:
#   Our frame processing: crop away the dashboard, then shrink to 64x64. Used for all our training.
# Inputs:
#   frame: uint8 array of shape (96, 96, 3), the raw CarRacing frame with values 0..255.
# Returns:
#   uint8 array of shape (64, 64, 3) with values 0..255.
def process_frame(frame):
    # Official: env.py line 12 — keep rows 0..83, so the speed bars of the dashboard are NOT visible.
    # cropped has shape (84, 96, 3).
    cropped = frame[0:CROP_ROWS, :, :]
    # Turn the numpy array into a PIL image so that PIL can resize it.
    image = Image.fromarray(cropped)
    # Shrink the image to 64x64 with bilinear interpolation (the method scipy's imresize used).
    resized_image = image.resize((SCREEN_SIZE, SCREEN_SIZE), resample=Image.BILINEAR)
    # Turn the PIL image back into a numpy array of shape (64, 64, 3), dtype uint8.
    processed = np.asarray(resized_image, dtype=np.uint8)
    # Give the processed frame back.
    return processed


# What it does:
#   Emulates the official frame processing exactly, including its accidental colour wrap-around.
#   Use this ONLY in tests/test_port.py, because the official weights were trained on these frames.
# Inputs:
#   frame: uint8 array of shape (96, 96, 3), the raw CarRacing frame with values 0..255.
# Returns:
#   uint8 array of shape (64, 64, 3) with values 0..255.
def process_frame_official(frame):
    # Official: env.py line 12 — crop rows 0..83 and scale to floats in [0, 1].
    # cropped has shape (84, 96, 3).
    cropped = frame[0:CROP_ROWS, :, :].astype(np.float64) / 255.0
    # Official: env.py line 13 — scipy.misc.imresize first stretches the image so that its smallest
    # value becomes 0 and its largest value becomes 255 (scipy "bytescale"). We do the same by hand.
    smallest_value = cropped.min()
    # Find the largest value in the whole frame (all three colour channels together, like scipy).
    largest_value = cropped.max()
    # Compute the range of values in this frame.
    value_range = largest_value - smallest_value
    # Check whether the frame is one flat colour, which would make the range zero.
    if value_range == 0:
        # scipy's bytescale uses a range of 1 in this case to avoid dividing by zero.
        value_range = 1.0
    # Stretch the values to 0..255 (scipy bytescale: (data - cmin) * 255 / (cmax - cmin)).
    stretched = (cropped - smallest_value) * (255.0 / value_range)
    # scipy bytescale: clip to 0..255, add 0.5 and cut off the decimals to get whole numbers.
    stretched_bytes = (np.clip(stretched, 0.0, 255.0) + 0.5).astype(np.uint8)
    # Turn the stretched array into a PIL image, as scipy's imresize does.
    image = Image.fromarray(stretched_bytes)
    # Official: env.py line 13 — resize to 64x64; scipy's imresize used bilinear interpolation.
    resized_image = image.resize((SCREEN_SIZE, SCREEN_SIZE), resample=Image.BILINEAR)
    # Turn the PIL image back into a numpy array of shape (64, 64, 3) with whole numbers 0..255.
    resized = np.asarray(resized_image, dtype=np.uint8)
    # Official: env.py line 14 — ((1.0 - obs) * 255).round().astype(np.uint8).
    # Because obs is already 0..255 (not 0..1), this number is between -64770 and 255.
    inverted = ((1.0 - resized.astype(np.float64)) * 255.0).round()
    # On the official machine, casting these negative numbers to uint8 wrapped around modulo 256.
    # We do the wrap-around by hand with whole numbers, so that it is the same on every computer.
    inverted_whole_numbers = inverted.astype(np.int64)
    # Wrap around modulo 256: pixel 0 becomes 255, and every other pixel p becomes p - 1.
    wrapped = np.mod(inverted_whole_numbers, 256)
    # Store the result as uint8, shape (64, 64, 3).
    processed = wrapped.astype(np.uint8)
    # Give the processed frame back.
    return processed
