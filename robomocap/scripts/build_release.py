"""Build the release folder: python -m robomocap.scripts.build_release --help."""

import sys

from ..export.release import main

if __name__ == "__main__":
    sys.exit(main())
