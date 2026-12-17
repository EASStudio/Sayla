#pragma once

#include <stdbool.h>

// Sayla's phoneme inventory: the sounds of American English, with the
// acoustic values format_synth.c needs to produce each one.
//
// Every sound is described by
//   - which class it belongs to (vowel, nasal, stop, ...), which decides
//     how it is excited: voicing, frication noise, a silent closure and
//     a burst, or a mix;
//   - the first three formants (vocal tract resonances) it aims for, and
//     for diphthongs a second set of formants it glides to;
//   - the bandwidths of those resonances, which set how sharp they are;
//   - a noise band for fricatives and stop bursts;
//   - a nominal duration.
//
// The formant values are the familiar textbook figures for an adult
// male speaker (the shape of the classic Peterson & Barney vowel chart).
// They are not used directly: format_synth.c scales them with the voice
// profile in voice_profile.h, which is what makes Sayla's voice sound
// like a girl rather than a man. Keeping the table in one reference
// voice means a different voice is one set of numbers, not a new table.
//
// Consonants are modeled by manner and place: nasals get a low first
// formant and heavy damping, fricatives a shaped noise band, stops a
// silent closure followed by a burst (and aspiration when voiceless),
// affricates a closure followed by a fricative. This is much closer to
// how the sounds actually work than a single "burst" for every stop,
// which is what made earlier versions unintelligible.

typedef enum
{
    // Pauses. Their length is what separates words, clauses and
    // sentences; text_to_phonemes.c chooses which one to emit.
    PH_SILENCE,   // between words
    PH_PAUSE,     // comma, semicolon, colon
    PH_FULLSTOP,  // end of a statement: the pitch falls into it
    PH_QUESTION,  // end of a question: the pitch rises into it

    // Vowels
    PH_IY,  // beet
    PH_IH,  // bit
    PH_EH,  // bet
    PH_AE,  // bat
    PH_AA,  // father
    PH_AO,  // bought
    PH_UH,  // book
    PH_UW,  // boot
    PH_AH,  // but
    PH_AX,  // about (reduced)
    PH_ER,  // bird, butter

    // Diphthongs: one sound that glides from one vowel target to another
    PH_EY,  // day
    PH_AY,  // buy
    PH_OY,  // boy
    PH_AW,  // now
    PH_OW,  // boat

    // Nasals
    PH_M, PH_N, PH_NG,

    // Stops (closure, then burst; the voiceless ones are aspirated)
    PH_P, PH_B, PH_T, PH_D, PH_K, PH_G,

    // Affricates (closure, then frication)
    PH_CH, PH_JH,

    // Fricatives
    PH_F, PH_V, PH_TH, PH_DH, PH_S, PH_Z, PH_SH, PH_ZH,
    PH_HH,  // "h": breath shaped by the following vowel

    // Approximants
    PH_L, PH_R, PH_W, PH_Y,

    PHONEME_COUNT
} Phoneme;

typedef enum
{
    CLS_SILENCE,
    CLS_VOWEL,
    CLS_NASAL,
    CLS_APPROXIMANT,
    CLS_FRICATIVE,
    CLS_STOP,
    CLS_AFFRICATE,
    CLS_ASPIRATE
} PhonemeClass;

typedef struct
{
    PhonemeClass cls;

    // Formant targets, in the reference voice (see the note above).
    // f1End/f2End/f3End are where a diphthong glides to; for every other
    // sound they are the same as f1/f2/f3.
    float f1, f2, f3;
    float f1End, f2End, f3End;
    float b1, b2, b3;       // bandwidths, Hz

    bool voiced;            // the vocal folds are running
    float amplitude;        // level of the voiced part, 0..1

    // Noise band: frication for fricatives and affricates, the burst for
    // stops. fricAmp is 0 for sounds with no noise at all.
    float fricFreq, fricBW, fricAmp;

    short durationMs;       // nominal length at a normal speaking rate
    short closureMs;        // stops and affricates: silence before the burst
    short aspirationMs;     // voiceless stops: breath after the burst
} PhonemeInfo;

extern const PhonemeInfo phonemeTable[PHONEME_COUNT];

// One sound in an utterance, with how strongly it is spoken. Stress
// makes a vowel longer, louder and higher in pitch; unstressed vowels
// are shortened, which is most of what makes speech sound like English
// rather than a list of syllables.
typedef enum
{
    STRESS_REDUCED = 0, // unstressed function words, schwa
    STRESS_NORMAL  = 1,
    STRESS_PRIMARY = 2
} StressLevel;

typedef struct
{
    unsigned char phoneme; // a Phoneme value
    unsigned char stress;  // a StressLevel value
} SpeechUnit;
