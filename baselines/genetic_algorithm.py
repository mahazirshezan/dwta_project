# baselines/genetic_algorithm.py

import random
import numpy as np


def fitness(individual, drones, targets):

    score = 0

    for drone_id, target_id in enumerate(individual):

        drone = drones[drone_id]
        target = targets[target_id]

        dx = drone.x - target.x
        dy = drone.y - target.y

        distance = np.sqrt(dx*dx + dy*dy)

        score += target.threat_level * 100 - distance

    return score


def mutate(individual, num_targets):

    i = random.randrange(len(individual))

    individual[i] = random.randrange(num_targets)


def crossover(parent1, parent2):

    point = random.randrange(len(parent1))

    child = parent1[:point] + parent2[point:]

    return child


def run_genetic(scenario):

    from environment.environment_utils import create_drones, create_targets

    drones = create_drones(
        scenario["num_drones"],
        scenario["map_size"]
    )

    targets = create_targets(
        scenario["num_targets"],
        scenario["map_size"]
    )

    population_size = 30
    generations = 50

    num_drones = scenario["num_drones"]
    num_targets = scenario["num_targets"]

    population = [

        [random.randrange(num_targets) for _ in range(num_drones)]

        for _ in range(population_size)
    ]

    for _ in range(generations):

        population.sort(

            key=lambda ind: fitness(ind, drones, targets),

            reverse=True
        )

        new_population = population[:10]

        while len(new_population) < population_size:

            p1 = random.choice(population[:10])
            p2 = random.choice(population[:10])

            child = crossover(p1, p2)

            if random.random() < 0.2:
                mutate(child, num_targets)

            new_population.append(child)

        population = new_population

    best = max(population, key=lambda ind: fitness(ind, drones, targets))

    return fitness(best, drones, targets)