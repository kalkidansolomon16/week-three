import unittest
from main import factorial, fibonacci, check_even_odd

class TestMain(unittest.TestCase):

    def test_factorial(self):
        self.assertEqual(factorial(0), 1)
        self.assertEqual(factorial(1), 1)
        self.assertEqual(factorial(5), 120)
        with self.assertRaises(ValueError):
            factorial(-1)

    def test_fibonacci(self):
        self.assertEqual(fibonacci(0), 0)
        self.assertEqual(fibonacci(1), 1)
        self.assertEqual(fibonacci(10), 55)
        with self.assertRaises(ValueError):
            fibonacci(-5)

    def test_check_even_odd(self):
        self.assertEqual(check_even_odd(2), "Even")
        self.assertEqual(check_even_odd(3), "Odd")
        self.assertEqual(check_even_odd(0), "Even")
        self.assertEqual(check_even_odd(-1), "Odd")

if __name__ == '__main__':
    unittest.main()
