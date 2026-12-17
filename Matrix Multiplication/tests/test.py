"""
Unit tests for matrix_multiplication_performance_benchmark.ipynb

Run from the project directory:
    python test.py

Requirements:
    pip install numpy pandas nbformat

The tests load the actual function definitions from the notebook, rather than
maintaining separate copies of the implementations.
"""

import ast
import unittest
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd


NOTEBOOK_PATH = (
    Path(__file__).resolve().parent.parent
    / "matrix_multiplication_performance_benchmark.ipynb"
)


def load_notebook_functions():
    """Load the project functions directly from their notebook code cells."""
    if not NOTEBOOK_PATH.exists():
        raise FileNotFoundError(
            f"Notebook not found: {NOTEBOOK_PATH}\n"
            "Place test.py beside matrix_multiplication_performance_benchmark.ipynb."
        )

    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    namespace = {"np": np, "pd": pd}

    required_functions = {
        "matrix_multiply_naive",
        "matrix_multiply_tiled",
        "compute_institutional_costs",
    }

    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue

        source = cell.source
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue

        # Compile only function definitions. Some notebook cells also execute
        # project calculations immediately after defining the function.
        function_nodes = [
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in required_functions
        ]
        if function_nodes:
            module = ast.Module(body=function_nodes, type_ignores=[])
            exec(compile(module, str(NOTEBOOK_PATH), "exec"), namespace)

    missing = required_functions.difference(namespace)
    if missing:
        raise RuntimeError(
            "Could not find these function definitions in the notebook: "
            + ", ".join(sorted(missing))
        )

    return namespace


FUNCTIONS = load_notebook_functions()
matrix_multiply_naive = FUNCTIONS["matrix_multiply_naive"]
matrix_multiply_tiled = FUNCTIONS["matrix_multiply_tiled"]
compute_institutional_costs = FUNCTIONS["compute_institutional_costs"]


class TestMatrixMultiplication(unittest.TestCase):
    """Validate custom matrix multiplication against NumPy."""

    def setUp(self):
        self.A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        self.B = np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
        self.expected = np.matmul(self.A, self.B)

    def test_naive_matches_numpy_for_rectangular_matrices(self):
        result = matrix_multiply_naive(self.A, self.B)
        np.testing.assert_allclose(result, self.expected)

    def test_tiled_matches_numpy_for_rectangular_matrices(self):
        result = matrix_multiply_tiled(self.A, self.B, block_size=2)
        np.testing.assert_allclose(result, self.expected)

    def test_tiled_handles_dimensions_not_divisible_by_block_size(self):
        rng = np.random.default_rng(42)
        A = rng.random((7, 5))
        B = rng.random((5, 9))

        result = matrix_multiply_tiled(A, B, block_size=3)
        np.testing.assert_allclose(result, A @ B, rtol=1e-10, atol=1e-10)

    def test_naive_identity_matrix(self):
        identity = np.eye(3)
        matrix = np.array([[2.0, 3.0, 4.0],
                           [5.0, 6.0, 7.0],
                           [8.0, 9.0, 10.0]])
        np.testing.assert_allclose(matrix_multiply_naive(matrix, identity), matrix)

    def test_tiled_identity_matrix(self):
        identity = np.eye(3)
        matrix = np.array([[2.0, 3.0, 4.0],
                           [5.0, 6.0, 7.0],
                           [8.0, 9.0, 10.0]])
        np.testing.assert_allclose(
            matrix_multiply_tiled(matrix, identity, block_size=2), matrix
        )

    def test_naive_rejects_incompatible_dimensions(self):
        with self.assertRaises(ValueError):
            matrix_multiply_naive(np.ones((2, 3)), np.ones((4, 2)))

    def test_tiled_rejects_incompatible_dimensions(self):
        with self.assertRaises(ValueError):
            matrix_multiply_tiled(np.ones((2, 3)), np.ones((4, 2)))

    def test_naive_rejects_non_2d_input(self):
        with self.assertRaises((ValueError, AttributeError)):
            matrix_multiply_naive(np.array([1, 2, 3]), np.ones((3, 2)))

    def test_tiled_rejects_non_2d_input(self):
        with self.assertRaises((ValueError, AttributeError)):
            matrix_multiply_tiled(np.array([1, 2, 3]), np.ones((3, 2)))




class TestInstitutionalCostCalculation(unittest.TestCase):
    """Validate the notebook's usage-by-pricing matrix calculation."""

    def test_costs_match_direct_matrix_multiplication(self):
        usage = np.array([[1.0, 2.0], [3.0, 4.0]])  # millions of tokens
        pricing = np.array([[2.0, 1.0], [5.0, 3.0]])
        models = ["Model_A", "Model_B"]
        df = pd.DataFrame({"Student_ID": ["S1", "S2"]})

        result_df, totals = compute_institutional_costs(
            usage_data=usage,
            pricing_rules=pricing,
            model_list=models,
            df=df,
        )

        expected_costs = usage @ pricing
        np.testing.assert_allclose(
            result_df[["Cost_Model_A", "Cost_Model_B"]].to_numpy(),
            expected_costs,
        )
        np.testing.assert_allclose(totals.to_numpy(), expected_costs.sum(axis=0))
        self.assertEqual(list(totals.index), models)

    def test_cost_function_rejects_incompatible_dimensions(self):
        usage = np.ones((2, 3))
        pricing = np.ones((2, 2))
        df = pd.DataFrame({"Student_ID": ["S1", "S2"]})

        with self.assertRaises(ValueError):
            compute_institutional_costs(
                usage_data=usage,
                pricing_rules=pricing,
                model_list=["Model_A", "Model_B"],
                df=df,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
