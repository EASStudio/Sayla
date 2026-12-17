// Module includes
#include "rng.h"

void rngSeed(Rng* rng, uint64_t seed)
{
    // splitmix64 scrambles the seed so small seeds (0, 1, 2...) still give
    // well-mixed, nonzero starting states.
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    rng->state = z ? z : 0x2545F4914F6CDD1DULL;
}

uint64_t rngNext(Rng* rng)
{
    uint64_t x = rng->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng->state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

double rngUniform(Rng* rng)
{
    return (double)(rngNext(rng) >> 11) * (1.0 / 9007199254740992.0);
}

double rngRange(Rng* rng, double lo, double hi)
{
    return lo + (hi - lo) * rngUniform(rng);
}

int rngInt(Rng* rng, int n)
{
    if (n <= 0) return 0;
    return (int)(rngUniform(rng) * (double)n);
}

void rngShuffle(Rng* rng, int* values, int count)
{
    for (int i = count - 1; i > 0; i--)
    {
        int j = rngInt(rng, i + 1);
        int tmp = values[i];
        values[i] = values[j];
        values[j] = tmp;
    }
}

Rng* globalRng(void)
{
    static Rng rng = { 0x853C49E6748FEA9BULL };
    return &rng;
}
