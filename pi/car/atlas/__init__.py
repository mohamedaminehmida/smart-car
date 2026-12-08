"""ATLAS: the consolidated line-following model (December 2026).

One lean pipeline instead of the stack of layers of the earlier rounds:

    frame -> tape likeness per pixel (vision.py, small learned model)
          -> evidence map of the floor around the car (memory.py, every view of every head pose fused)
          -> the line as a path, with a short prediction beyond what was seen (path.py)
          -> where to look next (gaze.py)  +  steering and speed (pilot.py)

See pi/car/atlas/README.md.
"""
