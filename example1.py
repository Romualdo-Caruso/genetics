#!/usr/bin/python3

"""
Genetic algorithm example: Finding roots of a polynomial.

This example uses the genetic algorithm framework to find complex roots
of a polynomial equation. Each specimen represents a complex number that
is evaluated as a potential root of the polynomial.

The polynomial being solved is: z^3 + 3z^2 - 2z + 1 = 0
"""

from genetics import Specimen, Specie, CrossoverMethod
from random import random
from typing import Tuple, Callable
import cmath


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
        
        This method provides backward compatibility with the old interface.
        
        Args:
            other (Point): The other parent point
            
        Returns:
            Point: A new point with complex number averaged from both parents
            
        Raises:
            TypeError: If other is not a Point instance
        """
        return self.crossover(other, CrossoverMethod.AVERAGE)

    def crossover(self, other: 'Point', method: CrossoverMethod = CrossoverMethod.AVERAGE,
                 **kwargs) -> 'Point':
        """
        Configurable crossover operation to create offspring from two parent points.
        
        Args:
            other (Point): The other parent point
            method (CrossoverMethod): The crossover method to use
            **kwargs: Additional parameters for specific crossover methods
                - weight: Weight for weighted average (0.0 to 1.0)
                - alpha: Alpha parameter for blend crossover
                - custom_func: Custom crossover function for CUSTOM method
            
        Returns:
            Point: A new point created using the specified crossover method
            
        Raises:
            TypeError: If other is not a Point instance
            ValueError: If crossover parameters are invalid
        """
        if not isinstance(other, Point):
            raise TypeError("Can only crossover with another Point")
        
        p = Point()
        
        if method == CrossoverMethod.AVERAGE:
            # Simple average of both parents
            p.z = (self.z + other.z) / 2.0
            
        elif method == CrossoverMethod.WEIGHTED_AVERAGE:
            # Weighted average based on fitness or specified weight
            weight = kwargs.get('weight')
            if weight is None:
                # Use fitness-based weighting if no weight specified
                total_fitness = abs(self.fitness) + abs(other.fitness)
                if total_fitness > 0:
                    # Higher fitness gets more weight
                    weight = abs(self.fitness) / total_fitness
                else:
                    weight = 0.5
            
            if not (0 <= weight <= 1):
                raise ValueError("Weight must be between 0 and 1")
            
            p.z = weight * self.z + (1 - weight) * other.z
            
        elif method == CrossoverMethod.GEOMETRIC_MEAN:
            # Geometric mean for complex numbers
            # Use polar form to avoid issues with negative numbers
            r1, theta1 = cmath.polar(self.z)
            r2, theta2 = cmath.polar(other.z)
            
            # Geometric mean of magnitudes
            r_mean = (r1 * r2) ** 0.5 if r1 > 0 and r2 > 0 else (abs(r1) + abs(r2)) / 2
            
            # Average of angles (handling wraparound)
            theta_diff = theta2 - theta1
            if theta_diff > cmath.pi:
                theta_diff -= 2 * cmath.pi
            elif theta_diff < -cmath.pi:
                theta_diff += 2 * cmath.pi
            theta_mean = theta1 + theta_diff / 2
            
            p.z = cmath.rect(r_mean, theta_mean)
            
        elif method == CrossoverMethod.RANDOM_CHOICE:
            # Randomly choose one parent's value
            p.z = self.z if random() < 0.5 else other.z
            
        elif method == CrossoverMethod.BLEND_ALPHA:
            # Blend crossover with alpha parameter
            alpha = kwargs.get('alpha', 0.5)
            if alpha < 0:
                raise ValueError("Alpha must be non-negative")
            
            # For complex numbers, apply blend to real and imaginary parts separately
            real_min = min(self.z.real, other.z.real)
            real_max = max(self.z.real, other.z.real)
            real_range = real_max - real_min
            real_new = real_min - alpha * real_range + random() * (real_range * (1 + 2 * alpha))
            
            imag_min = min(self.z.imag, other.z.imag)
            imag_max = max(self.z.imag, other.z.imag)
            imag_range = imag_max - imag_min
            imag_new = imag_min - alpha * imag_range + random() * (imag_range * (1 + 2 * alpha))
            
            p.z = complex(real_new, imag_new)
            
        elif method == CrossoverMethod.CUSTOM:
            # Use custom crossover function
            custom_func = kwargs.get('custom_func')
            if not callable(custom_func):
                raise ValueError("custom_func must be callable")
            
            try:
                p.z = custom_func(self.z, other.z)
            except Exception as e:
                raise RuntimeError(f"Custom crossover function failed: {e}")
        
        else:
            raise ValueError(f"Unknown crossover method: {method}")
        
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

    def getDiversityMetric(self) -> float:
        """
        Get a diversity metric based on the complex number's magnitude.
        
        This provides a better diversity measure than just fitness for
        complex numbers.
        
        Returns:
            float: The magnitude of the complex number
        """
        return abs(self.z)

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


def custom_crossover_func(z1: complex, z2: complex) -> complex:
    """
    Custom crossover function that creates a weighted average based on magnitude.
    
    Args:
        z1 (complex): First parent complex number
        z2 (complex): Second parent complex number
        
    Returns:
        complex: Offspring complex number
    """
    # Weight based on inverse of magnitude (smaller magnitude gets more weight)
    mag1, mag2 = abs(z1), abs(z2)
    if mag1 + mag2 > 0:
        weight1 = mag2 / (mag1 + mag2)  # Inverse weighting
        weight2 = mag1 / (mag1 + mag2)
    else:
        weight1 = weight2 = 0.5
    
    return weight1 * z1 + weight2 * z2


if __name__ == '__main__':
    try:
        # Demonstrate different crossover methods
        crossover_methods = [
            (CrossoverMethod.AVERAGE, {}, "Simple Average"),
            (CrossoverMethod.WEIGHTED_AVERAGE, {'weight': 0.7}, "Weighted Average (0.7)"),
            (CrossoverMethod.GEOMETRIC_MEAN, {}, "Geometric Mean"),
            (CrossoverMethod.BLEND_ALPHA, {'alpha': 0.3}, "Blend Alpha (0.3)"),
            (CrossoverMethod.CUSTOM, {'custom_func': custom_crossover_func}, "Custom Magnitude-Based")
        ]
        
        print("Testing different crossover methods:")
        print("=" * 60)
        
        for method, params, description in crossover_methods:
            print(f"\nTesting {description}...")
            
            # Create a species with the specified crossover method
            s = Specie(Point, 500, 2000, convergenceGenerations=50,
                      tournamentSize=5, adaptiveMutation=True,
                      initialMutationRate=2.0, finalMutationRate=0.05,
                      crossoverMethod=method, crossoverParams=params,
                      progressCallback=progress_callback, logInterval=200,
                      verbose=False)  # Set to True for detailed output
            
            # Run the evolutionary algorithm
            s.evolution()
            
            # Display results
            convergence_info = s.getConvergenceInfo()
            print(f"Result: {s.population[0].z:.6f}")
            print(f"Fitness: {s.population[0].fitness:.6e}")
            print(f"Generations: {s.generation}")
            print(f"Time: {convergence_info['total_time']:.2f}s")
            
            if s.population[0].isSolution():
                print("✓ Solution found!")
            else:
                print("✗ No solution found")
        
        print("\n" + "=" * 60)
        print("Detailed run with verbose output:")
        
        # Run one detailed example with verbose output
        s = Specie(Point, 1000, 5000, convergenceGenerations=100,
                  tournamentSize=5, adaptiveMutation=True,
                  initialMutationRate=2.0, finalMutationRate=0.05,
                  crossoverMethod=CrossoverMethod.BLEND_ALPHA,
                  crossoverParams={'alpha': 0.5},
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
        print(f'Crossover method: {convergence_info["crossover_method"]}')
        print(f'Crossover parameters: {convergence_info["crossover_params"]}')
        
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
