#!/usr/bin/python3

"""
Genetic algorithm example: Finding roots of a polynomial.

This example uses the genetic algorithm framework to find complex roots
of a polynomial equation. Each specimen represents a complex number that
is evaluated as a potential root of the polynomial.

The polynomial being solved is: z^3 + 3z^2 - 2z + 1 = 0
"""

from genetics import Specimen, Specie
from random import random
from typing import Tuple

class Point(Specimen):
    """
    A specimen representing a complex number as a potential polynomial root.
    
    This class implements a genetic algorithm approach to finding roots of
    a polynomial by treating complex numbers as specimens that evolve toward
    values that make the polynomial evaluate closer to zero.
    
    Class Attributes:
        mutationFactor (float): Controls the magnitude of random mutations
        initialSide (float): Range for initial random complex number generation
        maximumError (float): Acceptable error threshold for considering a solution
        polynomial (tuple): Coefficients of the polynomial (highest degree first)
    """
    
    mutationFactor: float = 1e-05
    initialSide: float = 1
    maximumError: float = 1e-03
    polynomial: Tuple[int, ...] = (1, 3, -2, 1)  # Represents z^3 + 3z^2 - 2z + 1

    def __init__(self) -> None:
        """Initialize a new Point with a random complex number."""
        super().__init__()
        self.z: complex = self.rnd(self.initialSide)

    def __add__(self, other: 'Point') -> 'Point':
        """
        Crossover operation: create offspring by averaging two parent complex numbers.
        
        Args:
            other (Point): The other parent point
            
        Returns:
            Point: A new point with complex number averaged from both parents
        """
        p = Point()
        p.z = (self.z + other.z) / 2.0
        return p

    def mutate(self) -> None:
        """
        Apply random mutation by adding a small random complex number.
        
        The mutation helps maintain genetic diversity and allows the algorithm
        to explore the complex plane around current solutions.
        """
        self.z += self.rnd(self.mutationFactor)

    def computeFitness(self) -> None:
        """
        Calculate fitness based on how close the polynomial evaluates to zero.
        
        Fitness is the negative absolute value of the polynomial evaluation,
        so points closer to actual roots (where polynomial ≈ 0) have higher fitness.
        """
        self.fitness = -abs(self.computePolynomial())

    def isSolution(self) -> bool:
        """
        Check if this point is close enough to a root to be considered a solution.
        
        Returns:
            bool: True if the polynomial evaluation is within the acceptable error threshold
        """
        return self.fitness > -1 * self.maximumError

    def __str__(self) -> str:
        """
        String representation of the point showing its complex value and fitness.
        
        Returns:
            str: Formatted string with root value and fitness
        """
        return 'Root: %s, Fitness: %s' % (self.z, self.fitness)

    def rnd(self, amplitude: float) -> complex:
        """
        Generate a random complex number within the specified amplitude.
        
        Args:
            amplitude (float): Maximum magnitude for real and imaginary parts
            
        Returns:
            complex: Random complex number with both parts in [-amplitude/2, amplitude/2]
        """
        x = (random() - 0.5) * amplitude
        y = (random() - 0.5) * amplitude
        return x + 1j * y

    def computePolynomial(self) -> complex:
        """
        Evaluate the polynomial at this point's complex number using Horner's method.
        
        Horner's method efficiently evaluates polynomials by factoring:
        a₃z³ + a₂z² + a₁z + a₀ = ((a₃z + a₂)z + a₁)z + a₀
        
        Returns:
            complex: The value of the polynomial at self.z
        """
        result: complex = 0
        for coef in self.polynomial:
            result = self.z * result + coef
        return result

if __name__ == '__main__':
    # Create a species with 1000 specimens and allow up to 10000 generations
    s = Specie(Point, 1000, 10000)
    
    # Run the evolutionary algorithm
    s.evolution()
    
    # Display results
    print('Polynomial coefficients:', Point.polynomial)
    print('Generations:', s.generation)
    print(s.population[0])  # Best solution found
