# Week 3 Project

## Overview

This repository contains a sample Python project developed to demonstrate proficiency in Git version control, Python programming, and Continuous Integration/Continuous Deployment (CI/CD) using GitHub Actions.

## Project Structure

- `main.py`: Contains core algorithms (Factorial, Fibonacci, Even/Odd check).
- `test_main.py`: Unit tests ensuring code correctness.
- `.github/workflows/ci.yml`: CI configuration to automatically run tests on push/pull requests.

## Setup and Usage

### Prerequisites

- Python 3.x installed

### Running the Application

To run the main script and see example outputs:

```bash
python main.py
```

### Running Tests

To execute the test suite:

```bash
python -m unittest test_main.py
```

## AI & CI/CD

This project integrates GitHub Actions to automatically run tests whenever code is pushed to the repository. This ensures that new changes do not break existing functionality.
