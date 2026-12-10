"""Hardware calibration of the simulator on the local Mac."""
import os
import sys

if hasattr(os, "geteuid") and os.geteuid() == 0:
    sys.dont_write_bytecode = True  # do not leave root-owned caches in the tree
