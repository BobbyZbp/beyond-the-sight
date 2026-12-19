"""RUN2 runner helper (new file): run sys_schematic.py `samples` with 4 worker processes instead of its built-in 8.
Usage: python run2_samples4.py --belief-dir D --row NAME   (same arguments as `sys_schematic.py samples`)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys_schematic as m
m.PROCS = 4
sys.argv = [sys.argv[0], 'samples'] + sys.argv[1:]
m.main()
