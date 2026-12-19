"""Replay wrapper for the A0-based system rows (task card A4 step 3): sys_replay.py unchanged, rows added.
    python sys_replay3.py --row SYS3|SYS3-C --point 0|2 --set demo
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys_replay as R  # noqa: E402
R.ROW['SYS3'] = dict(dir=R.OO + '/sys/belief3/SYS/p%d', teacher='A0')
R.ROW['SYS3-C'] = dict(dir=R.OO + '/sys/belief3/SYS-C/p%d', teacher='A0')
if __name__ == '__main__':
    R.main()
