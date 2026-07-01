#!/usr/bin/python3

from genetics import Specimen, Specie
from random import random

class Point(Specimen):
    mutationFactor = 1e-05
    initialSide = 1
    maximumError = 1e-03
    polynomial = (1,3,-2,1)

    def __init__(self):
        super().__init__()
        self.z = self.rnd(self.initialSide)

    def __add__(self,other):
        p = Point()
        self.z = (self.z + other.z) / 2.0
        return p

    def mutate(self):
        self.z += self.rnd(self.mutationFactor)

    def computeFitness(self):
        self.fitness = -abs(self.computePolynomial())

    def isSolution(self):
        return self.fitness > -1 * self.maximumError

    def __str__(self):
        return 'Root: %s, Fitness: %s' % (self.z,self.fitness)

    def rnd(self,amplitude):
        x = (random() - 0.5) * amplitude
        y = (random() - 0.5) * amplitude
        return x + 1j * y

    def computePolynomial(self):
        result = 0
        for coef in self.polynomial:
            result = self.z * result + coef
        return result

if __name__ == '__main__':
    s = Specie(Point,1000,10000)
    s.evolution()
    print('Polynomial coeficients:',Point.polynomial)
    print('Generations:', s.generation)
    print(s.population[0])
