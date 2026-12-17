#pragma once

// Core includes
#include <stdbool.h>

// A small calculator "tool". A 32/64-token neural network can't do
// arithmetic it hasn't memorized, so -- like larger assistants that hand
// math off to a tool -- Sayla spots plain arithmetic in a question
// ("what is 37 * 49", "18% of 250", "square root of 196", "2 to the power
// of 10") and computes it exactly instead of guessing.
//
// It only fires when the question reduces to numbers, operators and a few
// known functions. Anything with a variable ("2x + 3 = 11") or other
// leftover words is left to the model.

// If `question` is a calculation, writes a reply like "37 * 49 = 1813."
// into out and returns true.
bool tryCalculate(const char* question, char* out, int outSize);

// Evaluates an arithmetic expression (+ - * / ^ %, parentheses, unary minus,
// postfix !, sqrt/cbrt/sin/cos/tan/log/ln/abs/exp, pi, e). Trig functions
// use radians unless degrees is true. Returns false on a syntax or math error.
bool evaluateExpression(const char* expression, bool degrees, double* result);
