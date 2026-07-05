"""
A simple genetic algorithm framework.

This module provides base classes for implementing genetic algorithms:
- Specimen: Base class for individual solutions in the population
- Specie: Manages a population of specimens and handles evolution process
"""

from random import randint, sample
from typing import Type, List, Optional, Callable
import time


class Specimen:
    """
    Base class representing an individual specimen in a genetic algorithm
    population.
    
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

    def mutate(self, mutationRate: float = None) -> None:
        """
        Apply random mutations to the specimen to maintain genetic diversity.
        
        Args:
            mutationRate (float, optional): Custom mutation rate for this
                mutation. If None, uses the specimen's default rate.
        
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
    3. Select best specimens for reproduction using tournament selection
    4. Create offspring through crossover and mutation
    5. Replace worst specimens with offspring
    6. Repeat until solution found or max generations reached
    
    Uses elitism to ensure the best specimens always survive to the next
    generation. Includes early convergence detection to stop when population
    stops improving. Uses tournament selection for better genetic pressure in
    parent selection. Implements adaptive mutation rate that decreases as the
    algorithm converges. Provides optional progress tracking and logging for
    long-running evolutions.
    """

    def __init__(self, specimenClass: Type[Specimen], populationSize: int,
                 maxGenerations: int, eliteSize: int = None,
                 convergenceGenerations: int = None,
                 convergenceThreshold: float = 1e-10,
                 tournamentSize: int = None, adaptiveMutation: bool = True,
                 initialMutationRate: float = None,
                 finalMutationRate: float = None,
                 progressCallback: Optional[Callable] = None,
                 logInterval: int = None, verbose: bool = False) -> None:
        """
        Initialize a new species with a population of specimens.
        
        Args:
            specimenClass (Type[Specimen]): The class to use for creating
                specimens
            populationSize (int): Number of specimens in the population
            maxGenerations (int): Maximum number of generations to evolve
            eliteSize (int, optional): Number of best specimens to preserve
                each generation. Defaults to 10% of population size.
            convergenceGenerations (int, optional): Number of generations
                without improvement before stopping. Defaults to 5% of
                maxGenerations.
            convergenceThreshold (float, optional): Minimum improvement
                required to reset convergence counter. Defaults to 1e-10.
            tournamentSize (int, optional): Number of specimens competing in
                each tournament for parent selection. Defaults to 3.
            adaptiveMutation (bool, optional): Whether to use adaptive
                mutation rate. Defaults to True.
            initialMutationRate (float, optional): Starting mutation rate
                multiplier. Defaults to 1.0.
            finalMutationRate (float, optional): Ending mutation rate
                multiplier. Defaults to 0.1.
            progressCallback (Callable, optional): Function to call with
                progress updates. Should accept (generation, best_fitness,
                progress_percent).
            logInterval (int, optional): Log progress every N generations.
                Defaults to 1% of maxGenerations.
            verbose (bool, optional): Whether to print detailed progress
                information. Defaults to False.
                                     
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
        
        if (eliteSize is not None and
                (eliteSize < 0 or eliteSize >= populationSize)):
            raise ValueError("eliteSize must be between 0 and "
                           "populationSize-1")
        
        if (convergenceGenerations is not None and
                convergenceGenerations <= 0):
            raise ValueError("convergenceGenerations must be positive")
        
        if convergenceThreshold <= 0:
            raise ValueError("convergenceThreshold must be positive")
        
        if (tournamentSize is not None and
                (tournamentSize <= 0 or tournamentSize > populationSize)):
            raise ValueError("tournamentSize must be between 1 and "
                           "populationSize")
        
        if initialMutationRate is not None and initialMutationRate <= 0:
            raise ValueError("initialMutationRate must be positive")
        
        if finalMutationRate is not None and finalMutationRate <= 0:
            raise ValueError("finalMutationRate must be positive")
        
        if (initialMutationRate is not None and
                finalMutationRate is not None and
                finalMutationRate > initialMutationRate):
            raise ValueError("finalMutationRate should be <= "
                           "initialMutationRate")
        
        if logInterval is not None and logInterval <= 0:
            raise ValueError("logInterval must be positive")
        
        self.maxGenerations: int = maxGenerations
        self.population: List[Specimen] = []
        self.eliteSize: int = (eliteSize if eliteSize is not None
                              else max(1, populationSize // 10))
        self.convergenceGenerations: int = (
            convergenceGenerations if convergenceGenerations is not None
            else max(1, maxGenerations // 20))
        self.convergenceThreshold: float = convergenceThreshold
        self.tournamentSize: int = (tournamentSize if tournamentSize
                                   is not None else min(3, populationSize))
        
        # Adaptive mutation parameters
        self.adaptiveMutation: bool = adaptiveMutation
        self.initialMutationRate: float = (initialMutationRate
                                          if initialMutationRate is not None
                                          else 1.0)
        self.finalMutationRate: float = (finalMutationRate
                                        if finalMutationRate is not None
                                        else 0.1)
        self.currentMutationRate: float = self.initialMutationRate
        
        # Progress tracking parameters
        self.progressCallback: Optional[Callable] = progressCallback
        self.logInterval: int = (logInterval if logInterval is not None
                                else max(1, maxGenerations // 100))
        self.verbose: bool = verbose
        self.startTime: float = 0.0
        self.fitnessHistory: List[float] = []
        
        # Convergence tracking
        self.bestFitness: float = float('-inf')
        self.generationsWithoutImprovement: int = 0
        self.converged: bool = False
        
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
        
        # Initialize best fitness tracking
        if self.population:
            self.bestFitness = self.population[0].fitness
            self.fitnessHistory.append(self.bestFitness)

    def logProgress(self) -> None:
        """
        Log progress information for the current generation.
        
        Calls the progress callback if provided and prints progress
        information if verbose mode is enabled. Logs at the specified
        interval.
        """
        if self.generation % self.logInterval != 0 and self.generation != 1:
            return
        
        # Calculate progress percentage
        progress_percent = (self.generation / self.maxGenerations) * 100
        
        # Calculate elapsed time
        elapsed_time = time.time() - self.startTime
        
        # Estimate remaining time
        if self.generation > 1:
            time_per_generation = elapsed_time / (self.generation - 1)
            remaining_generations = self.maxGenerations - self.generation
            estimated_remaining = time_per_generation * remaining_generations
        else:
            estimated_remaining = 0
        
        # Call progress callback if provided
        if self.progressCallback:
            try:
                self.progressCallback(self.generation, self.bestFitness,
                                    progress_percent)
            except Exception as e:
                print(f"Warning: Progress callback failed: {e}")
        
        # Print verbose progress information
        if self.verbose:
            print(f"Generation {self.generation:6d}/{self.maxGenerations} "
                  f"({progress_percent:5.1f}%) | "
                  f"Best Fitness: {self.bestFitness:12.6e} | "
                  f"Mutation Rate: {self.currentMutationRate:6.4f} | "
                  f"No Improvement: {self.generationsWithoutImprovement:4d} | "
                  f"Elapsed: {elapsed_time:6.1f}s | "
                  f"ETA: {estimated_remaining:6.1f}s")

    def updateMutationRate(self) -> None:
        """
        Update the current mutation rate based on the generation progress.
        
        Uses exponential decay from initialMutationRate to finalMutationRate
        over the course of maxGenerations. This allows for broad exploration
        early in the evolution and fine-tuning as the algorithm converges.
        """
        if not self.adaptiveMutation:
            return
        
        # Calculate progress as a value between 0 and 1
        progress = min(self.generation / self.maxGenerations, 1.0)
        
        # Use exponential decay: rate = initial * (final/initial)^progress
        decay_factor = ((self.finalMutationRate / self.initialMutationRate)
                       ** progress)
        self.currentMutationRate = self.initialMutationRate * decay_factor

    def tournamentSelection(self) -> 'Specimen':
        """
        Select a parent using tournament selection.
        
        Tournament selection works by:
        1. Randomly selecting tournamentSize specimens from the population
        2. Returning the specimen with the highest fitness from this
           tournament
        
        This provides better genetic pressure than random selection while
        still maintaining diversity by giving weaker specimens a chance to
        compete.
        
        Returns:
            Specimen: The winner of the tournament (specimen with highest
                fitness)
            
        Raises:
            RuntimeError: If tournament selection fails
        """
        try:
            # Randomly select tournament participants
            if self.tournamentSize >= len(self.population):
                # If tournament size is >= population size, just return
                # the best
                return self.population[0]
            
            tournament_participants = sample(self.population,
                                           self.tournamentSize)
            
            # Return the specimen with the highest fitness
            winner = max(tournament_participants, key=lambda x: x.fitness)
            return winner
            
        except Exception as e:
            raise RuntimeError(f"Tournament selection failed: {e}")

    def reproduction(self) -> None:
        """
        Perform one generation of reproduction with elitism, tournament
        selection, and adaptive mutation rate.
        
        Preserves the best specimens (elite), uses tournament selection to
        choose parents from the population, creates offspring through
        crossover and mutation with the current adaptive mutation rate, then
        combines elite with offspring to form the next generation.
        
        Raises:
            RuntimeError: If reproduction fails due to specimen errors
        """
        n = len(self.population)
        m = n // 2  # Number of offspring to create
        
        if m == 0:
            raise RuntimeError("Population too small for reproduction")
        
        # Update mutation rate for this generation
        self.updateMutationRate()
        
        # Preserve elite specimens (best performers)
        elite = self.population[:self.eliteSize]
        
        # Create offspring using tournament selection for parent selection
        offspring = []
        for _ in range(m):
            try:
                # Use tournament selection to choose both parents
                father = self.tournamentSelection()
                mother = self.tournamentSelection()
                
                # Create offspring through crossover and mutation
                son = father + mother  # Crossover
                son.mutate(self.currentMutationRate)  # Adaptive mutation
                son.computeFitness()  # Evaluate new specimen
                offspring.append(son)
            except Exception as e:
                # Skip this offspring if creation fails, but continue with
                # others
                print(f"Warning: Failed to create offspring: {e}")
                continue
        
        if not offspring:
            raise RuntimeError("Failed to create any offspring")
        
        # Combine elite with offspring
        self.population = elite + offspring
        
        # Sort and keep only the population size limit
        self.population.sort(reverse=True)
        self.population = self.population[:n]

    def checkConvergence(self) -> None:
        """
        Check if the population has converged by comparing current best
        fitness with the previous best fitness.
        
        Updates convergence tracking variables and sets converged flag if
        no significant improvement has been seen for the specified number of
        generations.
        """
        if not self.population:
            return
        
        currentBestFitness = self.population[0].fitness
        
        # Track fitness history
        self.fitnessHistory.append(currentBestFitness)
        
        # Check if there's been significant improvement
        if currentBestFitness - self.bestFitness > self.convergenceThreshold:
            # Significant improvement found, reset counter
            self.bestFitness = currentBestFitness
            self.generationsWithoutImprovement = 0
        else:
            # No significant improvement
            self.generationsWithoutImprovement += 1
        
        # Check if we've converged
        if (self.generationsWithoutImprovement >=
                self.convergenceGenerations):
            self.converged = True

    def evolution(self) -> None:
        """
        Run the complete evolutionary process.
        
        Continues reproduction cycles until either:
        - A solution is found (best specimen satisfies isSolution())
        - Maximum number of generations is reached
        - Population converges (no improvement for convergenceGenerations)
        
        Raises:
            RuntimeError: If evolution fails due to population or reproduction
                errors
        """
        if not self.population:
            raise RuntimeError("Cannot evolve empty population")
        
        self.generation = 1
        self.converged = False
        self.startTime = time.time()
        
        if self.verbose:
            print(f"Starting evolution with {len(self.population)} specimens "
                  f"for up to {self.maxGenerations} generations")
            print(f"Elite size: {self.eliteSize}, "
                  f"Tournament size: {self.tournamentSize}")
            print(f"Convergence: {self.convergenceGenerations} generations, "
                  f"threshold: {self.convergenceThreshold}")
            if self.adaptiveMutation:
                print(f"Adaptive mutation: {self.initialMutationRate} → "
                      f"{self.finalMutationRate}")
            print("-" * 100)
        
        # Log initial progress
        self.logProgress()
        
        try:
            while (not self.population[0].isSolution() and
                   self.generation < self.maxGenerations and
                   not self.converged):
                
                self.reproduction()
                self.generation += 1
                self.checkConvergence()
                self.logProgress()
                
        except Exception as e:
            raise RuntimeError(f"Evolution failed at generation "
                             f"{self.generation}: {e}")
        
        # Final progress log
        if self.verbose:
            print("-" * 100)
            total_time = time.time() - self.startTime
            print(f"Evolution completed in {total_time:.2f} seconds")
            if self.population[0].isSolution():
                print("Solution found!")
            elif self.converged:
                print("Algorithm converged (no improvement)")
            else:
                print("Maximum generations reached")

    def getConvergenceInfo(self) -> dict:
        """
        Get information about the convergence status of the evolution.
        
        Returns:
            dict: Dictionary containing convergence information including:
                - converged: Whether the algorithm has converged
                - generations_without_improvement: Number of generations
                  without improvement
                - best_fitness: Current best fitness value
                - convergence_threshold: The threshold used for detecting
                  improvement
                - tournament_size: The size of tournaments used for parent
                  selection
                - adaptive_mutation: Whether adaptive mutation is enabled
                - current_mutation_rate: The current mutation rate multiplier
                - initial_mutation_rate: The starting mutation rate multiplier
                - final_mutation_rate: The ending mutation rate multiplier
                - fitness_history: List of best fitness values over
                  generations
                - total_time: Total evolution time in seconds
        """
        total_time = (time.time() - self.startTime
                     if self.startTime > 0 else 0)
        
        return {
            'converged': self.converged,
            'generations_without_improvement':
                self.generationsWithoutImprovement,
            'best_fitness': self.bestFitness,
            'convergence_threshold': self.convergenceThreshold,
            'tournament_size': self.tournamentSize,
            'adaptive_mutation': self.adaptiveMutation,
            'current_mutation_rate': self.currentMutationRate,
            'initial_mutation_rate': self.initialMutationRate,
            'final_mutation_rate': self.finalMutationRate,
            'fitness_history': self.fitnessHistory.copy(),
            'total_time': total_time
        }

    def getFitnessHistory(self) -> List[float]:
        """
        Get the history of best fitness values over generations.
        
        Returns:
            List[float]: List of best fitness values, one per generation
        """
        return self.fitnessHistory.copy()

    def getProgressBar(self, width: int = 50) -> str:
        """
        Generate a text-based progress bar showing evolution progress.
        
        Args:
            width (int): Width of the progress bar in characters
            
        Returns:
            str: Formatted progress bar string
        """
        progress = min(self.generation / self.maxGenerations, 1.0)
        filled = int(width * progress)
        bar = '█' * filled + '░' * (width - filled)
        percentage = progress * 100
        return f"[{bar}] {percentage:5.1f}%"
