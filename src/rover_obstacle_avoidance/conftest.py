"""Put the test helpers on the import path.

``test`` collides with a stdlib package name, so the simulator helper cannot
be imported as ``test.sim_world``. Adding the directory itself keeps the
import plain and works the same under pytest and under colcon test.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'test'))
