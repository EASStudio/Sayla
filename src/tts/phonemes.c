// Module includes
#include "phonemes.h"

// Designated initializers throughout (not positional) so reordering the
// Phoneme enum in phonemes.h can never silently misalign an entry with
// the wrong sound.
//
// Field order:
//   class,
//   f1, f2, f3            formant targets (reference voice, Hz)
//   f1End, f2End, f3End   where a diphthong glides to
//   b1, b2, b3            bandwidths
//   voiced, amplitude
//   fricFreq, fricBW, fricAmp
//   durationMs, closureMs, aspirationMs

#define SAME(a, b, c) (a), (b), (c) // reads as "glides nowhere"

const PhonemeInfo phonemeTable[PHONEME_COUNT] = {

    // ---- Pauses ----------------------------------------------------
    [PH_SILENCE]  = { CLS_SILENCE, 500, 1500, 2500, SAME(500, 1500, 2500), 100, 120, 160, false, 0.0f, 0, 0, 0.0f,  45, 0, 0 },
    [PH_PAUSE]    = { CLS_SILENCE, 500, 1500, 2500, SAME(500, 1500, 2500), 100, 120, 160, false, 0.0f, 0, 0, 0.0f, 190, 0, 0 },
    [PH_FULLSTOP] = { CLS_SILENCE, 500, 1500, 2500, SAME(500, 1500, 2500), 100, 120, 160, false, 0.0f, 0, 0, 0.0f, 320, 0, 0 },
    [PH_QUESTION] = { CLS_SILENCE, 500, 1500, 2500, SAME(500, 1500, 2500), 100, 120, 160, false, 0.0f, 0, 0, 0.0f, 320, 0, 0 },

    // ---- Vowels ----------------------------------------------------
    // Front vowels have a high second formant, back vowels a low one;
    // open vowels have a high first formant. /er/ is the odd one out:
    // its very low third formant is the acoustic signature of American
    // English "r".
    [PH_IY] = { CLS_VOWEL, 280, 2250, 2890, SAME(280, 2250, 2890), 55,  90, 160, true, 1.00f, 0, 0, 0.0f, 120, 0, 0 },
    [PH_IH] = { CLS_VOWEL, 400, 1920, 2560, SAME(400, 1920, 2560), 60,  95, 160, true, 0.95f, 0, 0, 0.0f,  90, 0, 0 },
    [PH_EH] = { CLS_VOWEL, 550, 1770, 2490, SAME(550, 1770, 2490), 70, 100, 160, true, 1.00f, 0, 0, 0.0f, 105, 0, 0 },
    [PH_AE] = { CLS_VOWEL, 690, 1660, 2400, SAME(690, 1660, 2400), 80, 100, 170, true, 1.00f, 0, 0, 0.0f, 135, 0, 0 },
    [PH_AA] = { CLS_VOWEL, 730, 1090, 2440, SAME(730, 1090, 2440), 85, 100, 170, true, 1.00f, 0, 0, 0.0f, 130, 0, 0 },
    [PH_AO] = { CLS_VOWEL, 590,  880, 2540, SAME(590,  880, 2540), 75, 100, 170, true, 1.00f, 0, 0, 0.0f, 130, 0, 0 },
    [PH_UH] = { CLS_VOWEL, 440, 1020, 2240, SAME(440, 1020, 2240), 65, 100, 160, true, 0.90f, 0, 0, 0.0f,  90, 0, 0 },
    [PH_UW] = { CLS_VOWEL, 310,  870, 2250, SAME(310,  870, 2250), 60,  95, 160, true, 0.95f, 0, 0, 0.0f, 120, 0, 0 },
    [PH_AH] = { CLS_VOWEL, 620, 1220, 2550, SAME(620, 1220, 2550), 80, 100, 170, true, 0.95f, 0, 0, 0.0f, 100, 0, 0 },
    [PH_AX] = { CLS_VOWEL, 500, 1480, 2500, SAME(500, 1480, 2500), 90, 110, 170, true, 0.70f, 0, 0, 0.0f,  65, 0, 0 },
    [PH_ER] = { CLS_VOWEL, 470, 1320, 1650, SAME(470, 1320, 1650), 70, 110, 180, true, 0.90f, 0, 0, 0.0f, 130, 0, 0 },

    // ---- Diphthongs ------------------------------------------------
    // These are why a vowel table alone isn't enough: "day" and "buy"
    // are a glide between two vowel positions, and rendering them as a
    // single steady vowel is a large part of what made earlier speech
    // unrecognizable.
    [PH_EY] = { CLS_VOWEL, 550, 1770, 2490, 350, 2200, 2900, 70, 100, 160, true, 1.00f, 0, 0, 0.0f, 165, 0, 0 },
    [PH_AY] = { CLS_VOWEL, 730, 1090, 2440, 350, 2150, 2850, 85, 100, 170, true, 1.00f, 0, 0, 0.0f, 180, 0, 0 },
    [PH_OY] = { CLS_VOWEL, 590,  880, 2540, 360, 2100, 2800, 75, 100, 170, true, 1.00f, 0, 0, 0.0f, 185, 0, 0 },
    [PH_AW] = { CLS_VOWEL, 730, 1090, 2440, 330,  900, 2250, 85, 100, 170, true, 1.00f, 0, 0, 0.0f, 180, 0, 0 },
    [PH_OW] = { CLS_VOWEL, 560,  900, 2500, 330,  880, 2250, 75, 100, 170, true, 1.00f, 0, 0, 0.0f, 160, 0, 0 },

    // ---- Nasals ----------------------------------------------------
    // Sound comes out of the nose: one low resonance, heavy damping,
    // and a quieter, muffled result. The second formant is what tells
    // m, n and ng apart.
    [PH_M]  = { CLS_NASAL, 260,  900, 2200, SAME(260,  900, 2200), 120, 200, 250, true, 0.85f, 0, 0, 0.0f, 70, 0, 0 },
    [PH_N]  = { CLS_NASAL, 260, 1650, 2650, SAME(260, 1650, 2650), 120, 200, 250, true, 0.85f, 0, 0, 0.0f, 70, 0, 0 },
    [PH_NG] = { CLS_NASAL, 260, 2100, 2800, SAME(260, 2100, 2800), 120, 200, 250, true, 0.85f, 0, 0, 0.0f, 80, 0, 0 },

    // ---- Stops -----------------------------------------------------
    // A stop is silence while the mouth is closed, then a burst of
    // noise at release. Voiceless stops add a breath (aspiration)
    // before the next vowel starts; voiced ones keep a faint buzz
    // during the closure instead.
    // Burst frequencies follow place of articulation: lips are low and
    // diffuse, the tongue tip is high, the tongue body is mid.
    [PH_P] = { CLS_STOP,  400, 1100, 2200, SAME(400, 1100, 2200), 120, 150, 200, false, 0.0f,  900, 1400, 0.30f, 12, 55, 42 },
    [PH_B] = { CLS_STOP,  350, 1100, 2200, SAME(350, 1100, 2200), 120, 150, 200, true,  0.18f, 800, 1400, 0.18f, 12, 45, 10 },
    [PH_T] = { CLS_STOP,  400, 1700, 2600, SAME(400, 1700, 2600), 120, 150, 200, false, 0.0f, 4000, 2000, 0.42f, 12, 50, 45 },
    [PH_D] = { CLS_STOP,  350, 1700, 2600, SAME(350, 1700, 2600), 120, 150, 200, true,  0.18f, 3600, 2000, 0.22f, 12, 42, 12 },
    [PH_K] = { CLS_STOP,  350, 1900, 2400, SAME(350, 1900, 2400), 120, 150, 200, false, 0.0f, 2100, 1400, 0.40f, 14, 55, 50 },
    [PH_G] = { CLS_STOP,  300, 1900, 2400, SAME(300, 1900, 2400), 120, 150, 200, true,  0.18f, 1900, 1400, 0.22f, 14, 45, 14 },

    // ---- Affricates ------------------------------------------------
    // A stop closure released into a fricative: "ch" is t + sh, "j" is
    // d + zh.
    [PH_CH] = { CLS_AFFRICATE, 400, 1800, 2600, SAME(400, 1800, 2600), 120, 200, 250, false, 0.0f,  2600, 1100, 0.55f, 75, 50, 0 },
    [PH_JH] = { CLS_AFFRICATE, 350, 1800, 2600, SAME(350, 1800, 2600), 120, 200, 250, true,  0.25f, 2500, 1100, 0.40f, 70, 40, 0 },

    // ---- Fricatives ------------------------------------------------
    // Noise made by forcing air through a narrow gap. The sibilants
    // (s, z, sh, zh) are loud and sharply tuned; f, v, th and dh are
    // quiet and spread out, which is why they are the easiest sounds to
    // mishear even in real speech.
    [PH_F]  = { CLS_FRICATIVE, 400, 1300, 2200, SAME(400, 1300, 2200), 200, 300, 400, false, 0.0f,  5000, 3500, 0.16f, 95, 0, 0 },
    [PH_V]  = { CLS_FRICATIVE, 350, 1300, 2200, SAME(350, 1300, 2200), 150, 250, 350, true,  0.35f, 4500, 3500, 0.12f, 70, 0, 0 },
    [PH_TH] = { CLS_FRICATIVE, 400, 1600, 2600, SAME(400, 1600, 2600), 200, 300, 400, false, 0.0f,  6000, 3000, 0.10f, 90, 0, 0 },
    [PH_DH] = { CLS_FRICATIVE, 350, 1600, 2600, SAME(350, 1600, 2600), 150, 250, 350, true,  0.40f, 5500, 3000, 0.10f, 60, 0, 0 },
    [PH_S]  = { CLS_FRICATIVE, 400, 1700, 2600, SAME(400, 1700, 2600), 200, 300, 400, false, 0.0f,  5600, 1200, 0.50f, 110, 0, 0 },
    [PH_Z]  = { CLS_FRICATIVE, 350, 1700, 2600, SAME(350, 1700, 2600), 150, 250, 350, true,  0.35f, 5200, 1200, 0.32f, 80, 0, 0 },
    [PH_SH] = { CLS_FRICATIVE, 400, 1800, 2500, SAME(400, 1800, 2500), 200, 300, 400, false, 0.0f,  2700, 1100, 1.00f, 115, 0, 0 },
    [PH_ZH] = { CLS_FRICATIVE, 350, 1800, 2500, SAME(350, 1800, 2500), 150, 250, 350, true,  0.35f, 2600, 1100, 0.63f, 85, 0, 0 },
    // "h" is breath through the shape of the vowel that follows it, so
    // it has no formants of its own: format_synth.c borrows the next
    // sound's.
    [PH_HH] = { CLS_ASPIRATE, 500, 1500, 2500, SAME(500, 1500, 2500), 200, 250, 350, false, 0.0f, 1200, 2500, 0.22f, 60, 0, 0 },

    // ---- Approximants ----------------------------------------------
    // Vowel-like, but quieter and quicker, and they pull the formants
    // of the vowels around them: that movement is how a listener hears
    // them at all.
    [PH_L] = { CLS_APPROXIMANT, 380, 1100, 2800, SAME(380, 1100, 2800), 80, 120, 200, true, 0.75f, 0, 0, 0.0f, 70, 0, 0 },
    [PH_R] = { CLS_APPROXIMANT, 340, 1150, 1500, SAME(340, 1150, 1500), 80, 120, 200, true, 0.80f, 0, 0, 0.0f, 75, 0, 0 },
    [PH_W] = { CLS_APPROXIMANT, 290,  650, 2200, SAME(290,  650, 2200), 70, 110, 180, true, 0.75f, 0, 0, 0.0f, 65, 0, 0 },
    [PH_Y] = { CLS_APPROXIMANT, 280, 2200, 3000, SAME(280, 2200, 3000), 70, 110, 180, true, 0.75f, 0, 0, 0.0f, 60, 0, 0 },
};
