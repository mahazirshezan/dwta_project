import numpy as np

class Target:

    def __init__(self, target_id, x, y):

        self.id = target_id
        self.x = float(x)
        self.y = float(y)

        self.value = 10
        self.alive = True

    def get_position(self):
        return np.array([self.x, self.y])

    def destroy(self):
        self.alive = False

    @property
    def destroyed(self):
        return not self.alive