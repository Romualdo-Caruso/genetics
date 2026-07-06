# Genetic Algorithm Framework

A flexible and comprehensive genetic algorithm framework written in Python, with advanced features for solving optimization problems.

## Overview

This framework provides a robust implementation of genetic algorithms with support for:

- **Multiple crossover methods** (average, weighted average, geometric mean, blend alpha, custom)
- **Adaptive mutation rates** that decrease over time for better convergence
- **Tournament selection** for improved genetic pressure
- **Elitism** to preserve the best solutions
- **Diversity monitoring** to prevent premature convergence
- **Early convergence detection** to stop when no improvement is found
- **Progress tracking and logging** for long-running optimizations
- **Configurable parameters** for fine-tuning algorithm behavior

## Files

- `genetics.py` - Core genetic algorithm framework with `Specimen` and `Specie` classes
- `example1.py` - Example implementation that finds complex roots of polynomials
- `README.md` - This documentation file

