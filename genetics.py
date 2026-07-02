"""
A simple genetic algorithm framework.

This module provides base classes for implementing genetic algorithms:
- Specimen: Base class for individual solutions in the population
- Specie: Manages a population of specimens and handles evolution process
"""

from random import randint
from typing import Type, List

class Specimen:
    """
    Base class representing an individual specimen in a genetic algorithm population.
    
    Each specimen has a fitness value and must implement methods for:
    - Crossover (reproduction with another specimen)
    - Mutation (random changes to improve diversity)
    - Fitness computation (evaluation of solution quality)
    - Solution checking (determining if the specimen solves the problem)
    """

    def __init__(self) -> None:
        """Initialize a new specimen with zero fitness."""
        self.fitness: float = 0

    def __lt__(self, other: 'Specimen') -> bool:
        """
        Compare specimens based on fitness for sorting.
        
        Args:
            other (Specimen): Another specimen to compare with
            
        Returns:
            bool: True if this specimen has lower fitness than other
        """
        return self.fitness < other.fitness

    def __add__(self, other: 'Specimen') -> 'Specimen':
        """
        Crossover operation to create offspring from two parent specimens.
        
        Args:
            other (Specimen): The other parent specimen
            
        Returns:
            Specimen: A new offspring specimen
            
        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        raise NotImplementedError()

    def mutate(self) -> None:
        """
        Apply random mutations to the specimen to maintain genetic diversity.
        
        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        raise NotImplementedError()

    def computeFitness(self) -> None:
        """
        Calculate and set the fitness value for this specimen.
        
        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        raise NotImplementedError()

    def isSolution(self) -> bool:
        """
        Check if this specimen represents a valid solution to the problem.
        
        Returns:
            bool: True if this specimen solves the problem
            
        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        raise NotImplementedError()

class Specie:
    """
    Manages a population of specimens and handles the evolutionary process.
    
    This class implements the main genetic algorithm loop:
    1. Initialize a population of random specimens
    2. Evaluate fitness of all specimens
    3. Select best specimens for reproduction
    4. Create offspring through crossover and mutation
    5. Replace worst specimens with offspring
    6. Repeat until solution found or max generations reached
    """

    def __init__(self, specimenClass: Type[Specimen], populationSize: int, maxGenerations: int) -> None:
        """
        Initialize a new species with a population of specimens.
        
        Args:
            specimenClass (Type[Specimen]): The class to use for creating specimens
            populationSize (int): Number of specimens in the population
            maxGenerations (int): Maximum number of generations to evolve
        """
        self.maxGenerations: int = maxGenerations
        self.population: List[Specimen] = []
        
        # Create initial population with random specimens
        for i in range(populationSize):
            specimen = specimenClass()
            specimen.computeFitness()
            self.population.append(specimen)
        
        # Sort population by fitness (best first)
        self.population.sort(reverse=True)
        self.generation: int = 1

    def reproduction(self) -> None:
        """
        Perform one generation of reproduction.
        
        Selects the best half of the population as parents, creates offspring
        through crossover and mutation, then replaces the worst specimens
        with the new offspring.
        """
        n = len(self.population)
        m = n // 2  # Fixed: removed -1 to create proper number of offspring
        
        # Create offspring from best specimens
        for father in self.population[0:m]:
            mother = self.population[randint(0, m-1)]  # Fixed: ensure valid index range
            son = father + mother  # Crossover
            son.mutate()          # Mutation
            son.computeFitness()  # Evaluate new specimen
            self.population.append(son)
        
        # Keep only the best specimens (natural selection)
        self.population.sort(reverse=True)
        self.population = self.population[0:n]

    def evolution(self) -> None:
        """
        Run the complete evolutionary process.
        
        Continues reproduction cycles until either:
        - A solution is found (best specimen satisfies isSolution())
        - Maximum number of generations is reached
        """
        self.generation = 1
        while not self.population[0].isSolution() and self.generation < self.maxGenerations:
            self.reproduction()
            self.generation += 1
