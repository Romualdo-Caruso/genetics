# Classes for a simple genetic algorithm

from random import randint

class Specimen:

    def __init__(self):
        self.fitness = 0

    def __lt__(self,other):
        return self.fitness < other.fitness

    def __add__(self,other):
        raise NotImplementedError()

    def mutate(self):
        raise NotImplementedError()

    def computeFitness(self):
        raise NotImplementedError()

    def isSolution(self):
        raise NotImplementedError()

class Specie:

    def __init__(self, specimenClass, populationSize, maxGenerations):
        self.maxGenerations = maxGenerations
        self.population = []
        for i in range(populationSize):
            specimen = specimenClass()
            specimen.computeFitness()
            self.population.append(specimen)
        self.population.sort(reverse = True)
        self.generation = 1

    def reproduction(self):
        n = len(self.population)
        m = n//2 - 1
        for father in self.population[0:m]:
            mother = self.population[randint(0,m)]
            son = father + mother
            son.mutate()
            son.computeFitness()
            self.population.append(son)
        self.population.sort(reverse = True)
        self.population = self.population[0:n]

    def evolution(self):
        self.generation = 1
        while not self.population[0].isSolution() and self.generation < self.maxGenerations:
            self.reproduction()
            self.generation += 1
