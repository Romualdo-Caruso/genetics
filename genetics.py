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
    
    Uses elitism to ensure the best specimens always survive to the next generation.
    """

    def __init__(self, specimenClass: Type[Specimen], populationSize: int, maxGenerations: int, eliteSize: int = None) -> None:
        """
        Initialize a new species with a population of specimens.
        
        Args:
            specimenClass (Type[Specimen]): The class to use for creating specimens
            populationSize (int): Number of specimens in the population
            maxGenerations (int): Maximum number of generations to evolve
            eliteSize (int, optional): Number of best specimens to preserve each generation.
                                     Defaults to 10% of population size.
                                     
        Raises:
            ValueError: If parameters are invalid
            TypeError: If specimenClass is not a subclass of Specimen
        """
        # Parameter validation
        if not issubclass(specimenClass, Specimen):
            raise TypeError("specimenClass must be a subclass of Specimen")
        
        if populationSize <= 0:
            raise ValueError("populationSize must be positive")
        
        if maxGenerations <= 0:
            raise ValueError("maxGenerations must be positive")
        
        if eliteSize is not None and (eliteSize < 0 or eliteSize >= populationSize):
            raise ValueError("eliteSize must be between 0 and populationSize-1")
        
        self.maxGenerations: int = maxGenerations
        self.population: List[Specimen] = []
        self.eliteSize: int = eliteSize if eliteSize is not None else max(1, populationSize // 10)
        
        # Create initial population with random specimens
        for i in range(populationSize):
            try:
                specimen = specimenClass()
                specimen.computeFitness()
                self.population.append(specimen)
            except Exception as e:
                raise RuntimeError(f"Failed to create specimen {i}: {e}")
        
        # Sort population by fitness (best first)
        self.population.sort(reverse=True)
        self.generation: int = 1

    def reproduction(self) -> None:
        """
        Perform one generation of reproduction with elitism.
        
        Preserves the best specimens (elite), selects parents from the better half
        of the population, creates offspring through crossover and mutation,
        then combines elite with offspring to form the next generation.
        
        Raises:
            RuntimeError: If reproduction fails due to specimen errors
        """
        n = len(self.population)
        m = n // 2  # Number of parents for reproduction
        
        if m == 0:
            raise RuntimeError("Population too small for reproduction")
        
        # Preserve elite specimens (best performers)
        elite = self.population[:self.eliteSize]
        
        # Create offspring from best specimens
        offspring = []
        for father in self.population[0:m]:
            try:
                mother = self.population[randint(0, m-1)]
                son = father + mother  # Crossover
                son.mutate()          # Mutation
                son.computeFitness()  # Evaluate new specimen
                offspring.append(son)
            except Exception as e:
                # Skip this offspring if creation fails, but continue with others
                print(f"Warning: Failed to create offspring: {e}")
                continue
        
        if not offspring:
            raise RuntimeError("Failed to create any offspring")
        
        # Combine elite with offspring
        self.population = elite + offspring
        
        # Sort and keep only the population size limit
        self.population.sort(reverse=True)
        self.population = self.population[:n]

    def evolution(self) -> None:
        """
        Run the complete evolutionary process.
        
        Continues reproduction cycles until either:
        - A solution is found (best specimen satisfies isSolution())
        - Maximum number of generations is reached
        
        Raises:
            RuntimeError: If evolution fails due to population or reproduction errors
        """
        if not self.population:
            raise RuntimeError("Cannot evolve empty population")
        
        self.generation = 1
        try:
            while not self.population[0].isSolution() and self.generation < self.maxGenerations:
                self.reproduction()
                self.generation += 1
        except Exception as e:
            raise RuntimeError(f"Evolution failed at generation {self.generation}: {e}")
