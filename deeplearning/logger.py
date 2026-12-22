# Adapted from `funcshape/logging.py` in funcshape (https://github.com/jorgenriseth/funcshape) by Jørgen Riseth,
# which is licensed under the GNU General Public License v3.0 (https://github.com/jorgenriseth/funcshape/blob/main/LICENSE).
# Modified in 2026 for this project: renamed; no change of the code.

"""
Method: DLD (deep learning of diffeomorphisms; `dl` in the names).

Loggers that follow the optimizer.
"""

import time


class Logger:
    def __init__(self, interval):
        self.interval = interval
        self.start()

    def start(self):
        self.tic = time.time()

    def stop(self):
        self.toc = time.time()
        print()
        print(f"Finished training in {self.toc - self.tic:.5f}s")

    def log(self, *, it, value, **kwargs):
        if self.interval > 0 and it % self.interval == 0:
            print("[Iter %5d] loss: %.6f" % (it + 1, value))


class TimeLogger(Logger):
    def __init__(self):
        super().__init__(0)


class Silent(TimeLogger):
    def stop(self):
        pass
