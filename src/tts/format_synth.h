#pragma once

#include "phonemes.h"
#include "voice_profile.h"

// Formant speech synthesis, from scratch: no TTS library, no recorded
// audio, no model file. The signal chain is the classic cascade
// arrangement, which is what makes the vowels come out recognizable:
//
//   pitch pulses -> glottal shaping -> F1 -> F2 -> F3 -> F4 -> lip radiation
//                                  \                        /
//                 breath noise -----                       /
//                 frication noise -> noise band ----------
//
// - The source is a train of pulses at the pitch frequency, smoothed by
//   a low-pass "glottal" filter so it falls off with frequency the way a
//   real voice does, instead of the flat, buzzy impulse train earlier
//   versions used.
// - The four resonators in series are the vocal tract. Running them in
//   series (not in parallel, summed) is what gives the right relative
//   loudness between formants automatically.
// - Lip radiation is a first difference, which tilts the spectrum back
//   up by 6 dB per octave, as radiating from the mouth does.
// - Frication noise (s, sh, f, stop bursts) is shaped by its own band
//   and added in parallel, since it is made at the front of the mouth
//   rather than at the vocal folds.
//
// Formant targets glide from sound to sound and voicing runs
// continuously across neighbouring voiced sounds, so words come out
// joined up rather than as a string of separate beeps. Stops get a
// real silent closure, a burst and (when voiceless) aspiration.
// Pitch falls across an utterance, lifts on stressed syllables, and
// falls or rises at the end depending on the punctuation.

// How often the filter coefficients are recomputed, in samples. Every
// sample would be wasteful; this is about 1.5 ms at 22 kHz, far below
// what anyone can hear as a step.
#define SYNTH_PARAM_UPDATE 32

// Peak level of the rendered audio, out of 32767.
#define SYNTH_PEAK 26000.0f

// Relative levels of the three sources before the final leveling pass.
// They set how loud a fricative is next to a vowel, which matters for
// intelligibility: real "s" and "sh" are close to a vowel in loudness,
// while "f" and "th" are far quieter.
#define SYNTH_VOICED_GAIN    1.0f
#define SYNTH_BREATH_GAIN    0.30f
#define SYNTH_FRICATION_GAIN 0.160f

// Renders an utterance to 16-bit mono PCM and returns the number of
// samples written.
int synthesizeSpeech(const SpeechUnit* units, int unitCount, short* outSamples, int maxSamples, int sampleRate);

// Same, with a specific voice instead of Sayla's own (used by tools and
// tests).
int synthesizeSpeechWithVoice(const SpeechUnit* units, int unitCount, short* outSamples, int maxSamples, int sampleRate, const VoiceProfile* voice);
