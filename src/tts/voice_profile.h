#pragma once

// A voice is a handful of numbers on top of the phoneme table: how high
// the pitch sits, how much the vocal tract scales the reference formants
// in phonemes.c, how breathy the voice is, and how fast it speaks.
//
// The reference numbers in phonemes.c describe an adult male vocal
// tract, about 17 cm long. A woman's is roughly 15% shorter and a girl's
// shorter still, and resonances scale inversely with length, so the same
// vowel comes out with formants around 15-20% higher. Pitch is a
// separate thing entirely: it comes from how fast the vocal folds
// vibrate, which is why raising pitch alone gives the "chipmunk" effect
// rather than a different speaker. Sayla's voice changes both, plus a
// little breathiness, which is characteristic of young female voices and
// also softens the buzz of a synthesized one.

typedef struct
{
    const char* name;
    float f0Start;        // pitch at the start of an utterance, Hz
    float f0End;          // pitch at the end: speech drifts down as it goes
    float f0StressBoost;  // how much a stressed syllable lifts the pitch, 0..1
    float formantScale;   // multiplies the reference formants in phonemes.c
    float bandwidthScale; // multiplies the reference bandwidths
    float breathiness;    // aspiration noise mixed into voicing, 0..1
    float rate;           // 1.0 = the nominal durations in phonemes.c
} VoiceProfile;

// Sayla's voice: a girl. Pitch around 215 Hz (roughly an octave above a
// typical adult male), formants 18% higher, and a touch of breath.
#define SAYLA_VOICE_GIRL { "girl", 218.0f, 186.0f, 0.10f, 1.18f, 1.10f, 0.22f, 1.0f }

// The same synthesizer with the reference vocal tract and a low pitch,
// kept so the voice can be changed by swapping one constant, and so the
// effect of the voice profile is easy to hear.
#define SAYLA_VOICE_LOW  { "low",  118.0f,  98.0f, 0.08f, 1.00f, 1.00f, 0.10f, 1.0f }

extern const VoiceProfile saylaVoice;
