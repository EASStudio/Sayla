#pragma once

// A two-pole resonant filter: the building block format_synth.c uses for
// every formant, for the noise bands of fricatives, and (as a low-pass)
// for the shape of a glottal pulse.
//
//   y[n] = b0 * x[n] + a1 * y[n-1] + a2 * y[n-2]
//
// The coefficients come straight from where the poles sit: a radius set
// by the bandwidth (how quickly the resonance dies away) and an angle
// set by the frequency.
//
// b0 normalizes the filter to unit gain at DC rather than at the peak.
// That is what a formant synthesizer needs: chaining four of these in
// series then gives each formant its natural relative loudness, and the
// overall level of a vowel stays sane instead of collapsing by a factor
// of a million. (An earlier version normalized to the peak, which made
// vowels effectively silent next to the noise of the consonants.)

typedef struct
{
    float a1, a2, b0;
    float y1, y2; // filter history (previous two outputs)
} Resonator;

// A resonance at `freq` with the given bandwidth.
void resonatorSetCoefficients(Resonator* r, float freq, float bandwidth, float sampleRate);

// Two real poles together, which makes a smooth low-pass falling at
// 12 dB per octave: the shape of the pulse a voice makes.
void resonatorSetLowPass(Resonator* r, float cutoff, float sampleRate);

// A band-pass normalized to unit gain at its own peak instead of at DC.
// The noise bands of fricatives use this, so that "s" high up and "sh"
// lower down come out at the level asked for rather than at whatever the
// filter's shape happens to give.
void resonatorSetBandPass(Resonator* r, float freq, float bandwidth, float sampleRate);

void resonatorReset(Resonator* r);
void resonatorSetup(Resonator* r, float freq, float bandwidth, float sampleRate);
float resonatorProcess(Resonator* r, float x);
