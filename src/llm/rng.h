#pragma once

// Core includes
#include <stdint.h>

// A tiny, fast, seedable random number generator (xorshift64*), so each
// training thread can have its own stream instead of sharing rand() --
// rand()'s hidden global state isn't safe to use from several threads at
// once, and results become reproducible for a given seed.

typedef struct
{
    uint64_t state;
} Rng;

void rngSeed(Rng* rng, uint64_t seed);
uint64_t rngNext(Rng* rng);
double rngUniform(Rng* rng);                   // [0, 1)
double rngRange(Rng* rng, double lo, double hi); // [lo, hi)
int rngInt(Rng* rng, int n);                   // [0, n)
void rngShuffle(Rng* rng, int* values, int count);

// Shared generator for model initialization and sampling on the main
// thread. Only use it from one thread at a time.
Rng* globalRng(void);
