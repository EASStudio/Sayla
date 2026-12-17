#pragma once

#include "phonemes.h"

// Turns English text into the sounds to speak.
//
// Three steps:
//
// 1. Read the text into words. Numbers, symbols and code-ish spellings
//    become words first: "18%" -> "eighteen percent", "x^2" -> "x to the
//    power of two", "3.14" -> "three point one four", "getValue" -> "get
//    value", "API" -> "ay pee eye". Earlier versions skipped anything
//    that wasn't a letter, so a reply full of numbers was spoken with
//    the numbers missing.
//
// 2. Look each word up in a small dictionary of the words English
//    spelling lies about ("the", "one", "said", "enough", ...), and of
//    the terms Sayla says most ("physics", "python", "radius").
//
// 3. Anything not in the dictionary goes through spelling-to-sound
//    rules that look at the letters around each letter, so "c" is /s/ in
//    "city" but /k/ in "cat", "e" at the end of "make" is silent and
//    makes the "a" long, and "-ed" is /t/, /d/ or /id/ depending on what
//    comes before it.
//
// Each word also gets a stress mark: the vowel a word leans on is
// longer, louder and a little higher in pitch, and short function words
// ("a", "of", "is") are reduced. That rhythm is a large part of what
// makes a sentence sound like speech instead of a list of syllables.
//
// English spelling is genuinely ambiguous, so rules alone will always
// mispronounce some words ("read" changes with tense, "live" with part
// of speech). The dictionary is where those are fixed, one word at a
// time.

// Fills `out` with the sounds of `text` and returns how many were
// written.
int textToPhonemes(const char* text, SpeechUnit* out, int maxUnits);