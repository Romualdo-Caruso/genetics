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
        initialSide (float): Range for initial random complex number
            generation
        maximumError (float): Acceptable error threshold for considering a
            solution
        polynomial (tuple): Coefficients of the polynomial (highest degree
            first)
    """
    
    mutationFactor: float = 1e-05
    initialSide: float = 1
    maximumError: float = 1e-03
    polynomial: Tuple[int, ...] = (1, 3, -2, 1)  # z^3 + 3z^2 - 2z + 1

    def __init__(self) -> None:
        """
        Initialize a new Point with a random complex number.
        
        Raises:
            ValueError: If class attributes are invalid
        """
        # Parameter validation
        if self.mutationFactor <= 0:
            raise ValueError("mutationFactor must be positive")
        
        if self.initialSide <= 0:
            raise ValueError("initialSide must be positive")
        
        if self.maximumError <= 0:
            raise ValueError("maximumError must be positive")
        
        if not self.polynomial or len(self.polynomial) == 0:
            raise ValueError("polynomial must not be empty")
        
        super().__init__()
        self.z: complex = self.rnd(self.initialSide)

    def __add__(self, other: 'Point') -> 'Point':
        """
        Crossover operation: create offspring by averaging two parent complex
        numbers.
        
        Args:
            other (Point): The other parent point
            
        Returns:
            Point: A new point with complex number averaged from both parents
            
        Raises:
            TypeError: If other is not a Point instance
        """
        if not isinstance(other, Point):
            raise TypeError("Can only crossover with another Point")
        
        p = Point()
        p.z = (self.z + other.z) / 2.0
        return p

    def mutate(self, mutationRate: float = None) -> None:
        """
        Apply random mutation by adding a small random complex number.
        
        The mutation helps maintain genetic diversity and allows the algorithm
        to explore the complex plane around current solutions.
        
        Args:
            mutationRate (float, optional): Multiplier for the mutation
                factor. If None, uses 1.0 (no scaling).
        """
        try:
            # Use adaptive mutation rate if provided
            effective_mutation_factor = self.mutationFactor
            if mutationRate is not None:
                effective_mutation_factor *= mutationRate
            
            self.z += self.rnd(effective_mutation_factor)
        except Exception as e:
            # If mutation fails, keep the original value
            print(f"Warning: Mutation failed: {e}")

    def computeFitness(self) -> None:
        """
        Calculate fitness based on how close the polynomial evaluates to zero.
        
        Fitness is the negative absolute value of the polynomial evaluation,
        so points closer to actual roots (where polynomial ≈ 0) have higher
        fitness.
        
        Raises:
            RuntimeError: If fitness computation fails
        """
        try:
            poly_value = self.computePolynomial()
            self.fitness = -abs(poly_value)
        except Exception as e:
            # Set very low fitness if computation fails
            self.fitness = float('-inf')
            print(f"Warning: Fitness computation failed for {self.z}: {e}")

    def isSolution(self) -> bool:
        """
        Check if this point is close enough to a root to be considered a
        solution.
        
        Returns:
            bool: True if the polynomial evaluation is within the acceptable
                error threshold
        """
        try:
            return self.fitness > -1 * self.maximumError
        except Exception:
            return False

    def __str__(self) -> str:
        """
        String representation of the point showing its complex value and
        fitness.
        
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
            complex: Random complex number with both parts in
                [-amplitude/2, amplitude/2]
            
        Raises:
            ValueError: If amplitude is not positive
        """
        if amplitude <= 0:
            raise ValueError("amplitude must be positive")
        
        x = (random() - 0.5) * amplitude
        y = (random() - 0.5) * amplitude
        return x + 1j * y

    def computePolynomial(self) -> complex:
        """
        Evaluate the polynomial at this point's complex number using Horner's
        method.
        
        Horner's method efficiently evaluates polynomials by factoring:
        a₃z³ + a₂z² + a₁z + a₀ = ((a₃z + a₂)z + a₁)z + a₀
        
        Returns:
            complex: The value of the polynomial at self.z
            
        Raises:
            ValueError: If polynomial is empty
            OverflowError: If computation results in overflow
        """
        if not self.polynomial:
            raise ValueError("Cannot evaluate empty polynomial")
        
        try:
            result: complex = 0
            for coef in self.polynomial:
                result = self.z * result + coef
            
            # Check for overflow/invalid results
            if not (abs(result.real) < float('inf') and
                    abs(result.imag) < float('inf')):
                raise OverflowError("Polynomial evaluation resulted in "
                                  "overflow")
            
            return result
        except Exception as e:
            raise RuntimeError(f"Polynomial evaluation failed: {e}")


def progress_callback(generation: int, best_fitness: float,
                     progress_percent: float) -> None:
    """
    Custom progress callback function for demonstration.
    
    Args:
        generation (int): Current generation number
        best_fitness (float): Best fitness value in current generation
        progress_percent (float): Progress percentage (0-100)
    """
    if generation % 500 == 0:  # Log every 500 generations
        print(f"Custom callback: Gen {generation}, "
              f"Fitness: {best_fitness:.6e}, "
              f"Progress: {progress_percent:.1f}%")


if __name__ == '__main__':
    try:
        # Create a species with 1000 specimens and allow up to 10000
        # generations. Use early convergence detection: stop if no
        # improvement for 100 generations. Use tournament selection with
        # tournament size of 5 for better genetic pressure. Use adaptive
        # mutation: start with high mutation rate (2.0) and decay to low
        # (0.05). Enable verbose progress tracking with custom callback and
        # 50-generation intervals
        s = Specie(Point, 1000, 10000, convergenceGenerations=100,
                  tournamentSize=5, adaptiveMutation=True,
                  initialMutationRate=2.0, finalMutationRate=0.05,
                  progressCallback=progress_callback, logInterval=50,
                  verbose=True)
        
        # Run the evolutionary algorithm
        s.evolution()
        
        # Display results
        print('\nFinal Results:')
        print('=' * 50)
        print('Polynomial coefficients:', Point.polynomial)
        print('Generations:', s.generation)
        print(s.population[0])  # Best solution found
        
        # Display convergence information
        convergence_info = s.getConvergenceInfo()
        print(f'\nEvolution Summary:')
        print(f'Total time: {convergence_info["total_time"]:.2f} seconds')
        print(f'Generations per second: '
              f'{s.generation / convergence_info["total_time"]:.1f}')
        
        if convergence_info['converged']:
            print(f"Algorithm converged after "
                  f"{convergence_info['generations_without_improvement']} "
                  f"generations without improvement")
        else:
            print("Algorithm completed without convergence")
        
        print(f"Tournament size used: {convergence_info['tournament_size']}")
        
        if convergence_info['adaptive_mutation']:
            print(f"Adaptive mutation: "
                  f"{convergence_info['initial_mutation_rate']:.2f} → "
                  f"{convergence_info['final_mutation_rate']:.2f}")
            print(f"Final mutation rate: "
                  f"{convergence_info['current_mutation_rate']:.4f}")
        
        # Show progress bar
        print(f"\nProgress: {s.getProgressBar()}")
        
        # Show fitness improvement
        fitness_history = s.getFitnessHistory()
        if len(fitness_history) > 1:
            initial_fitness = fitness_history[0]
            final_fitness = fitness_history[-1]
            improvement = final_fitness - initial_fitness
            print(f"Fitness improvement: {initial_fitness:.6e} → "
                  f"{final_fitness:.6e} (Δ{improvement:.6e})")
        
    except Exception as e:
        print(f"Error: {e}")
