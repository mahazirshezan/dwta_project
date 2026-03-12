# environment/action_space.py

class ActionSpace:

    def __init__(self, num_targets):

        self.n = num_targets

    def sample(self):

        import random

        return random.randrange(self.n)