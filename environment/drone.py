import numpy as np

class Drone:

    def __init__(self, drone_id, x, y):

        self.id = drone_id

        self.x = float(x)
        self.y = float(y)

        self.energy = 100
        self.alive = True

        self.assigned_target = None

    def get_position(self):

        return np.array([self.x, self.y])


    def move(self, action, step_size=5):

        if not self.alive or self.energy <= 0:
            return

        if action == 0:
            self.y += step_size
        elif action == 1:
            self.y -= step_size
        elif action == 2:
            self.x -= step_size
        elif action == 3:
            self.x += step_size
        elif action == 4:
            pass

        self.energy -= 1


    def move_towards(self, target, step_size=5):

        if not self.alive or self.energy <= 0:
            return

        dx = target.x - self.x
        dy = target.y - self.y

        dist = np.sqrt(dx**2 + dy**2)

        if dist == 0:
            return

        self.x += step_size * dx / dist
        self.y += step_size * dy / dist

        self.energy -= 1


    def distance_to(self, target):

        dx = self.x - target.x
        dy = self.y - target.y

        return np.sqrt(dx**2 + dy**2)