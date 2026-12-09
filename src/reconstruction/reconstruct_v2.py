"""Old module name, kept so earlier commands and notes still work: use src.reconstruction.pipeline."""
import sys

from src.reconstruction import pipeline as _pipeline

if __name__ == "__main__":
    _pipeline._main()
else:
    sys.modules[__name__] = _pipeline
