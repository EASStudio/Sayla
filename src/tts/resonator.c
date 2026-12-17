// Module includes
#include "resonator.h"

// Core includes
#include <math.h>

// The synthesizer is plain C with no dependency on the UI toolkit, so it
// defines its own PI rather than borrowing raylib's.
#ifndef RESONATOR_PI
  #define RESONATOR_PI 3.14159265358979323846f
#endif

void resonatorSetCoefficients(Resonator* r, float freq, float bandwidth, float sampleRate)
{
    if (freq < 20.0f) freq = 20.0f;
    if (freq > sampleRate * 0.48f) freq = sampleRate * 0.48f;
    if (bandwidth < 10.0f) bandwidth = 10.0f;

    // Pole radius from the bandwidth, pole angle from the frequency.
    float radius = expf(-RESONATOR_PI * bandwidth / sampleRate);
    float theta = 2.0f * RESONATOR_PI * freq / sampleRate;

    r->a1 = 2.0f * radius * cosf(theta);
    r->a2 = -radius * radius;

    // Unit gain at DC: H(1) = b0 / (1 - a1 - a2) = 1. See resonator.h for
    // why this normalization and not a peak one.
    r->b0 = 1.0f - r->a1 - r->a2;
}

void resonatorSetBandPass(Resonator* r, float freq, float bandwidth, float sampleRate)
{
    resonatorSetCoefficients(r, freq, bandwidth, sampleRate);

    // Rescale so the gain is 1 at the resonance itself, computed from
    // this filter's own transfer function at z = e^(j*theta) rather than
    // from a remembered constant.
    if (freq < 20.0f) freq = 20.0f;
    if (freq > sampleRate * 0.48f) freq = sampleRate * 0.48f;
    float theta = 2.0f * RESONATOR_PI * freq / sampleRate;
    float denomReal = 1.0f - r->a1 * cosf(theta) - r->a2 * cosf(2.0f * theta);
    float denomImag = r->a1 * sinf(theta) + r->a2 * sinf(2.0f * theta);
    r->b0 = sqrtf(denomReal * denomReal + denomImag * denomImag);
}

void resonatorSetLowPass(Resonator* r, float cutoff, float sampleRate)
{
    if (cutoff < 10.0f) cutoff = 10.0f;
    float radius = expf(-2.0f * RESONATOR_PI * cutoff / sampleRate);
    r->a1 = 2.0f * radius;
    r->a2 = -radius * radius;
    r->b0 = 1.0f - r->a1 - r->a2;
}

void resonatorReset(Resonator* r)
{
    r->y1 = 0.0f;
    r->y2 = 0.0f;
}

void resonatorSetup(Resonator* r, float freq, float bandwidth, float sampleRate)
{
    resonatorSetCoefficients(r, freq, bandwidth, sampleRate);
    resonatorReset(r);
}

float resonatorProcess(Resonator* r, float x)
{
    float y = r->b0 * x + r->a1 * r->y1 + r->a2 * r->y2;
    r->y2 = r->y1;
    r->y1 = y;
    return y;
}
