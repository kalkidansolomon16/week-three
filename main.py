def factorial(n):
    """
    Calculate the factorial of a non-negative integer n.
    
    Args:
        n (int): A non-negative integer.
        
    Returns:
        int: The factorial of n.
        
    Raises:
        ValueError: If n is negative.
    """
    if n < 0:
        raise ValueError("Factorial is not defined for negative numbers.")
    if n == 0 or n == 1:
        return 1
    return n * factorial(n - 1)

def fibonacci(n):
    """
    Return the nth Fibonacci number.
    
    Args:
        n (int): The position in the Fibonacci sequence (0-indexed).
        
    Returns:
        int: The nth Fibonacci number.
        
    Raises:
        ValueError: If n is negative.
    """
    if n < 0:
        raise ValueError("Fibonacci is not defined for negative numbers.")
    if n == 0:
        return 0
    if n == 1:
        return 1
    
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b

def check_even_odd(n):
    """
    Check if a number is even or odd.
    
    Args:
        n (int): The number to check.
        
    Returns:
        str: "Even" if n is even, "Odd" otherwise.
    """
    return "Even" if n % 2 == 0 else "Odd"

if __name__ == "__main__":
    print(f"Factorial of 5: {factorial(5)}")
    print(f"Fibonacci number at index 10: {fibonacci(10)}")
    print(f"Is 42 even or odd? {check_even_odd(42)}")
