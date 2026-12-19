"""T6 of the "Does it overfit?" tests: train_lora.py unchanged, restricted to a subset of the training recordings.
    torchrun ... ovf_train_lora.py --scenes-file F --heldout K --out DIR --steps 525 [--hard-end EPOCH] [--dry]
The subset must be inside train_lora's own training list for that held-out fold (asserted). Everything else is train_lora.main()."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_lora as TL  # noqa: E402

i = sys.argv.index('--scenes-file'); SUB = [l.strip() for l in open(sys.argv[i + 1]) if l.strip()]; del sys.argv[i:i + 2]
_orig = TL.scenes_for


def scenes_for(heldout):
    tr, ho = _orig(heldout)
    assert set(SUB) <= set(tr) and not set(SUB) & set(ho), 'subset outside the training list'
    return sorted(SUB), ho


TL.scenes_for = scenes_for
if __name__ == '__main__':
    TL.main()
