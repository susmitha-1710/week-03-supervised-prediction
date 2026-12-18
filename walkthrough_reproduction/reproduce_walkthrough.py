"""Walkthrough reproduction folder.

This file demonstrates the separate walkthrough run using a small, explicit
sample input. The Sheet 3 walkthrough itself was not attached to the request,
so replace SAMPLE_X and SAMPLE_Y with its exact supplied values if they differ.
"""
import numpy as np
from sklearn.linear_model import LinearRegression

SAMPLE_X = np.array([[1], [2], [3], [4], [5]], dtype=float)
SAMPLE_Y = np.array([2, 4, 6, 8, 10], dtype=float)

model = LinearRegression()
model.fit(SAMPLE_X, SAMPLE_Y)
sample_input = np.array([[6.0]])
print("Walkthrough sample input:", sample_input.ravel().tolist())
print("Walkthrough predicted output:", model.predict(sample_input).round(3).tolist())
