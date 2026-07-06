"""
A simple genetic algorithm framework.

This module provides base classes for implementing genetic algorithms:
- Specimen: Base class for individual solutions in the population
- Specie: Manages a population of specimens and handles evolution process
"""

from random import randint, sample, random
from typing import Type, List, Optional, Callable, Union
import time
from enum import Enum


class CrossoverMethod(Enum):
    """
    Enumeration of available crossover methods.
    
    Each method represents a different strategy for combining two parent
    specimens to create offspring.
    """
    AVERAGE = "average"
    WEIGHTED_AVERAGE = "weighted_average"
    GEOMETRIC_MEAN = "geometric_mean"
    RANDOM_CHOICE = "random_choice"
    BLEND_ALPHA = "blend_alpha"
    CUSTOM = "custom"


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
        Default crossover operation to create offspring from two parent specimens.
        
        This method provides backward compatibility. New implementations should
        override the crossover method instead.
        
        Args:
            other (Specimen): The other parent specimen
            
        Returns:
            Specimen: A new offspring specimen
            
        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        return self.crossover(other, CrossoverMethod.AVERAGE)

    def crossover(self, other: 'Specimen', method: CrossoverMethod = CrossoverMethod.AVERAGE,
                 **kwargs) -> 'Specimen':
        """
        Crossover operation to create offspring from two parent specimens.
        
        Args:
            other (Specimen): The other parent specimen
            method (CrossoverMethod): The crossover method to use
            **kwargs: Additional parameters for specific crossover methods
                - weight: Weight for weighted average (0.0 to 1.0)
                - alpha: Alpha parameter for blend crossover
                - custom_func: Custom crossover function for CUSTOM method
            
        Returns:
            Specimen: A new offspring specimen
            
        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        raise NotImplementedError("Subclasses must implement crossover method")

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

    def getDiversityMetric(self) -> float:
        """
        Get a numeric value representing this specimen for diversity calculation.
        
        This method should return a representative numeric value that can be
        used to measure population diversity. For example, this could be the
        fitness value, a hash of the specimen's parameters, or a custom
        diversity metric.
        
        Returns:
            float: A numeric value representing this specimen
            
        Note:
            Default implementation uses fitness. Subclasses should override
            this method if they have better diversity metrics available.
        """
        return self.fitness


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
    long-running evolutions. Monitors population diversity to prevent premature
    convergence by maintaining genetic diversity. Supports configurable
    crossover methods for different reproduction strategies.
    """

    def __init__(self, specimenClass: Type[Specimen], populationSize: int,
                 maxGenerations: int, eliteSize: int = None,
                 convergenceGenerations: int = None,
                 convergenceThreshold: float = 1e-10,
                 tournamentSize: int = None, adaptiveMutation: bool = True,
                 initialMutationRate: float = None,
                 finalMutationRate: float = None,
                 diversityMonitoring: bool = True,
                 diversityThreshold: float = None,
                 diversityMutationBoost: float = None,
                 crossoverMethod: CrossoverMethod = CrossoverMethod.AVERAGE,
                 crossoverParams: dict = None,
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
            diversityMonitoring (bool, optional): Whether to monitor and
                maintain population diversity. Defaults to True.
            diversityThreshold (float, optional): Minimum diversity level
                below which mutation rate is boosted. Defaults to 0.1.
            diversityMutationBoost (float, optional): Multiplier applied to
                mutation rate when diversity is low. Defaults to 3.0.
            crossoverMethod (CrossoverMethod, optional): The crossover method
                to use for reproduction. Defaults to AVERAGE.
            crossoverParams (dict, optional): Parameters for the crossover
                method. Defaults to empty dict.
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
        
        if (diversityThreshold is not None and
                (diversityThreshold < 0 or diversityThreshold > 1)):
            raise ValueError("diversityThreshold must be between 0 and 1")
        
        if (diversityMutationBoost is not None and
                diversityMutationBoost <= 0):
            raise ValueError("diversityMutationBoost must be positive")
        
        if not isinstance(crossoverMethod, CrossoverMethod):
            raise TypeError("crossoverMethod must be a CrossoverMethod enum")
        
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
        
        # Diversity monitoring parameters
        self.diversityMonitoring: bool = diversityMonitoring
        self.diversityThreshold: float = (diversityThreshold
                                         if diversityThreshold is not None
                                         else 0.1)
        self.diversityMutationBoost: float = (diversityMutationBoost
                                             if diversityMutationBoost is not None
                                             else 3.0)
        self.currentDiversity: float = 1.0
        self.diversityHistory: List[float] = []
        self.lowDiversityGenerations: int = 0
        
        # Crossover parameters
        self.crossoverMethod: CrossoverMethod = crossoverMethod
        self.crossoverParams: dict = crossoverParams if crossoverParams is not None else {}
        
        # Validate crossover parameters
        self._validateCrossoverParams()
        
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
        
        # Initialize diversity tracking
        if self.diversityMonitoring:
            self.currentDiversity = self.calculateDiversity()
            self.diversityHistory.append(self.currentDiversity)

    def _validateCrossoverParams(self) -> None:
        """
        Validate crossover parameters based on the selected method.
        
        Raises:
            ValueError: If crossover parameters are invalid for the method
        """
        if self.crossoverMethod == CrossoverMethod.WEIGHTED_AVERAGE:
            weight = self.crossoverParams.get('weight', 0.5)
            if not isinstance(weight, (int, float)) or weight < 0 or weight > 1:
                raise ValueError("weight parameter for weighted average must be between 0 and 1")
        
        elif self.crossoverMethod == CrossoverMethod.BLEND_ALPHA:
            alpha = self.crossoverParams.get('alpha', 0.5)
            if not isinstance(alpha, (int, float)) or alpha < 0:
                raise ValueError("alpha parameter for blend crossover must be non-negative")
        
        elif self.crossoverMethod == CrossoverMethod.CUSTOM:
            custom_func = self.crossoverParams.get('custom_func')
            if not callable(custom_func):
                raise ValueError("custom_func parameter must be callable for custom crossover")

    def calculateDiversity(self) -> float:
        """
        Calculate the diversity of the current population.
        
        Diversity is measured as the normalized standard deviation of the
        diversity metrics of all specimens in the population. A value of 0
        indicates all specimens are identical, while higher values indicate
        greater diversity.
        
        Returns:
            float: Diversity value between 0 and 1, where 0 is no diversity
                and 1 is maximum diversity
        """
        if len(self.population) <= 1:
            return 0.0
        
        try:
            # Get diversity metrics from all specimens
            metrics = [specimen.getDiversityMetric() for specimen in self.population]
            
            # Calculate mean
            mean_metric = sum(metrics) / len(metrics)
            
            # Calculate variance
            variance = sum((metric - mean_metric) ** 2 for metric in metrics) / len(metrics)
            
            # Calculate standard deviation
            std_dev = variance ** 0.5
            
            # Normalize by the range of values to get a value between 0 and 1
            if len(metrics) > 1:
                metric_range = max(metrics) - min(metrics)
                if metric_range > 0:
                    normalized_diversity = std_dev / metric_range
                    # Clamp to [0, 1] range
                    return min(1.0, max(0.0, normalized_diversity))
            
            return 0.0
            
        except Exception as e:
            # If diversity calculation fails, assume low diversity
            if self.verbose:
                print(f"Warning: Diversity calculation failed: {e}")
            return 0.0

    def checkDiversity(self) -> None:
        """
        Check population diversity and update diversity tracking.
        
        Updates the current diversity measure and tracks how many generations
        have had low diversity. This information is used to boost mutation
        rates when diversity becomes too low.
        """
        if not self.diversityMonitoring:
            return
        
        self.currentDiversity = self.calculateDiversity()
        self.diversityHistory.append(self.currentDiversity)
        
        # Track consecutive generations with low diversity
        if self.currentDiversity < self.diversityThreshold:
            self.lowDiversityGenerations += 1
        else:
            self.lowDiversityGenerations = 0

    def getDiversityAdjustedMutationRate(self) -> float:
        """
        Get the mutation rate adjusted for current population diversity.
        
        If diversity monitoring is enabled and diversity is below the
        threshold, the mutation rate is boosted to increase genetic diversity.
        
        Returns:
            float: The adjusted mutation rate
        """
        base_rate = self.currentMutationRate
        
        if (self.diversityMonitoring and 
            self.currentDiversity < self.diversityThreshold):
            # Boost mutation rate when diversity is low
            adjusted_rate = base_rate * self.diversityMutationBoost
            return adjusted_rate
        
        return base_rate

    def logProgress(self) -> None:
        """
        Log progress information for the current generation.
        
        Calls the progress callback if provided and prints progress
        information if verbose mode is enabled. Logs at the specified
        interval. Includes diversity information when diversity monitoring
        is enabled.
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
            diversity_info = ""
            if self.diversityMonitoring:
                diversity_info = (f" | Diversity: {self.currentDiversity:6.4f} "
                                f"(Low: {self.lowDiversityGenerations:3d})")
            
            effective_mutation = self.getDiversityAdjustedMutationRate()
            mutation_info = f"Mutation Rate: {effective_mutation:6.4f}"
            if effective_mutation != self.currentMutationRate:
                mutation_info += f" (base: {self.currentMutationRate:6.4f})"
            
            crossover_info = f"Crossover: {self.crossoverMethod.value}"
            
            print(f"Generation {self.generation:6d}/{self.maxGenerations} "
                  f"({progress_percent:5.1f}%) | "
                  f"Best Fitness: {self.bestFitness:12.6e} | "
                  f"{mutation_info} | "
                  f"{crossover_info} | "
                  f"No Improvement: {self.generationsWithoutImprovement:4d}"
                  f"{diversity_info} | "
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
        selection, configurable crossover, and adaptive mutation rate.
        
        Preserves the best specimens (elite), uses tournament selection to
        choose parents from the population, creates offspring through
        configurable crossover and mutation with the current adaptive mutation
        rate (adjusted for diversity), then combines elite with offspring to
        form the next generation.
        
        Raises:
            RuntimeError: If reproduction fails due to specimen errors
        """
        n = len(self.population)
        m = n // 2  # Number of offspring to create
        
        if m == 0:
            raise RuntimeError("Population too small for reproduction")
        
        # Update mutation rate for this generation
        self.updateMutationRate()
        
        # Get diversity-adjusted mutation rate
        effective_mutation_rate = self.getDiversityAdjustedMutationRate()
        
        # Preserve elite specimens (best performers)
        elite = self.population[:self.eliteSize]
        
        # Create offspring using tournament selection for parent selection
        offspring = []
        for _ in range(m):
            try:
                # Use tournament selection to choose both parents
                father = self.tournamentSelection()
                mother = self.tournamentSelection()
                
                # Create offspring through configurable crossover and mutation
                son = father.crossover(mother, self.crossoverMethod, **self.crossoverParams)
                son.mutate(effective_mutation_rate)  # Diversity-adjusted mutation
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
        
        Includes diversity monitoring to prevent premature convergence and
        configurable crossover methods for different reproduction strategies.
        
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
            if self.diversityMonitoring:
                print(f"Diversity monitoring: threshold {self.diversityThreshold}, "
                      f"boost factor {self.diversityMutationBoost}")
            print(f"Crossover method: {self.crossoverMethod.value}")
            if self.crossoverParams:
                print(f"Crossover parameters: {self.crossoverParams}")
            print("-" * 120)
        
        # Log initial progress
        self.logProgress()
        
        try:
            while (not self.population[0].isSolution() and
                   self.generation < self.maxGenerations and
                   not self.converged):
                
                self.reproduction()
                self.generation += 1
                self.checkConvergence()
                self.checkDiversity()
                self.logProgress()
                
        except Exception as e:
            raise RuntimeError(f"Evolution failed at generation "
                             f"{self.generation}: {e}")
        
        # Final progress log
        if self.verbose:
            print("-" * 120)
            total_time = time.time() - self.startTime
            print(f"Evolution completed in {total_time:.2f} seconds")
            if self.population[0].isSolution():
                print("Solution found!")
            elif self.converged:
                print("Algorithm converged (no improvement)")
            else:
                print("Maximum generations reached")
            
            if self.diversityMonitoring:
                avg_diversity = sum(self.diversityHistory) / len(self.diversityHistory)
                min_diversity = min(self.diversityHistory)
                print(f"Diversity stats - Average: {avg_diversity:.4f}, "
                      f"Minimum: {min_diversity:.4f}, "
                      f"Final: {self.currentDiversity:.4f}")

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
                - diversity_monitoring: Whether diversity monitoring is enabled
                - current_diversity: Current population diversity level
                - diversity_threshold: Threshold below which mutation is boosted
                - diversity_mutation_boost: Multiplier for low diversity
                - low_diversity_generations: Consecutive generations with low diversity
                - crossover_method: The crossover method being used
                - crossover_params: Parameters for the crossover method
                - fitness_history: List of best fitness values over
                  generations
                - diversity_history: List of diversity values over generations
                - total_time: Total evolution time in seconds
        """
        total_time = (time.time() - self.startTime
                     if self.startTime > 0 else 0)
        
        info = {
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
            'crossover_method': self.crossoverMethod.value,
            'crossover_params': self.crossoverParams.copy(),
            'fitness_history': self.fitnessHistory.copy(),
            'total_time': total_time
        }
        
        # Add diversity information if monitoring is enabled
        if self.diversityMonitoring:
            info.update({
                'diversity_monitoring': self.diversityMonitoring,
                'current_diversity': self.currentDiversity,
                'diversity_threshold': self.diversityThreshold,
                'diversity_mutation_boost': self.diversityMutationBoost,
                'low_diversity_generations': self.lowDiversityGenerations,
                'diversity_history': self.diversityHistory.copy()
            })
        else:
            info['diversity_monitoring'] = False
        
        return info

    def getFitnessHistory(self) -> List[float]:
        """
        Get the history of best fitness values over generations.
        
        Returns:
            List[float]: List of best fitness values, one per generation
        """
        return self.fitnessHistory.copy()

    def getDiversityHistory(self) -> List[float]:
        """
        Get the history of population diversity values over generations.
        
        Returns:
            List[float]: List of diversity values, one per generation.
                Returns empty list if diversity monitoring is disabled.
        """
        if self.diversityMonitoring:
            return self.diversityHistory.copy()
        return []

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
