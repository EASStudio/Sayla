// Module includes
#include "format_synth.h"
#include "resonator.h"

// Core includes
#include <math.h>
#include <stdlib.h>
#include <string.h>

const VoiceProfile saylaVoice = SAYLA_VOICE_GIRL;

// ---------------------------------------------------------------------------
// Noise
// ---------------------------------------------------------------------------

static unsigned int noiseState = 22222u;

static float noiseSample(void)
{
    // xorshift32, then mapped to -1..1. Deterministic on purpose: the
    // same text always renders to the same audio, which makes the voice
    // testable.
    noiseState ^= noiseState << 13;
    noiseState ^= noiseState >> 17;
    noiseState ^= noiseState << 5;
    return (float)((int)(noiseState & 0xffffu) - 32768) / 32768.0f;
}

// ---------------------------------------------------------------------------
// Utterance plan
// ---------------------------------------------------------------------------
//
// Every sound becomes one to three segments: a fricative is one, a
// voiceless stop is three (closure, burst, aspiration). A segment holds
// constant excitation levels and the formant targets the tract glides
// between while it plays.

typedef struct
{
    float f1, f2, f3;
    float b1, b2, b3;
} Tract;

typedef struct
{
    int samples;
    float av;            // voicing level
    float af;            // frication level
    float ah;            // aspiration (breath) level
    float fricFreq, fricBW;
    Tract start, end;    // formant targets at the segment's start and end
    bool burstDecay;     // a stop burst: loud at the release, gone in a few ms
    unsigned char stress;
    int startSample;            // where this segment begins in the utterance
    int phraseStart, phraseEnd; // sample range of the phrase this belongs to
    signed char phraseTone;     // -1 falls (statement), +1 rises (question), 0 flat
    signed char pauseTone;      // for a pause segment: what it ends the phrase with
} Segment;

#define MAX_SEGMENTS 12288

static Segment segments[MAX_SEGMENTS]; // speak() runs on one thread; see voice.c

static Tract tractOf(const PhonemeInfo* info, bool useEnd, const VoiceProfile* voice)
{
    Tract t;
    float fs = voice->formantScale;
    float bs = voice->bandwidthScale;
    t.f1 = (useEnd ? info->f1End : info->f1) * fs;
    t.f2 = (useEnd ? info->f2End : info->f2) * fs;
    t.f3 = (useEnd ? info->f3End : info->f3) * fs;
    t.b1 = info->b1 * bs;
    t.b2 = info->b2 * bs;
    t.b3 = info->b3 * bs;
    return t;
}

// The sound a stop or an "h" borrows its formants from: the next real
// voiced sound, because that transition is what tells a listener where
// in the mouth the consonant was made.
static int nextVoicedUnit(const SpeechUnit* units, int count, int from)
{
    for (int i = from; i < count; i++)
    {
        PhonemeClass cls = phonemeTable[units[i].phoneme].cls;
        if (cls == CLS_VOWEL || cls == CLS_NASAL || cls == CLS_APPROXIMANT) return i;
        if (cls == CLS_SILENCE) return -1;
    }
    return -1;
}

static int durationFor(const PhonemeInfo* info, unsigned char stress, const VoiceProfile* voice)
{
    float d = (float)info->durationMs;
    if (info->cls == CLS_VOWEL)
    {
        if (stress == STRESS_PRIMARY) d *= 1.25f;
        else if (stress == STRESS_REDUCED) d *= 0.62f;
    }
    else if (stress == STRESS_REDUCED)
    {
        d *= 0.88f;
    }
    d /= (voice->rate > 0.1f ? voice->rate : 1.0f);
    return (int)(d + 0.5f);
}

static int msToSamples(float ms, int sampleRate)
{
    int n = (int)(ms * (float)sampleRate / 1000.0f + 0.5f);
    return n > 0 ? n : 1;
}

// Turns the utterance into segments. Returns how many were produced.
static int planUtterance(const SpeechUnit* units, int unitCount, int sampleRate,
                         const VoiceProfile* voice, int* outTotalSamples)
{
    int count = 0;
    int totalSamples = 0;

    for (int i = 0; i < unitCount && count < MAX_SEGMENTS - 3; i++)
    {
        Phoneme ph = (Phoneme)units[i].phoneme;
        if (ph >= PHONEME_COUNT) continue;
        const PhonemeInfo* info = &phonemeTable[ph];
        unsigned char stress = units[i].stress;

        Tract self = tractOf(info, false, voice);
        Tract selfEnd = tractOf(info, true, voice);

        int nextVoiced = nextVoicedUnit(units, unitCount, i + 1);
        Tract ahead = self;
        if (nextVoiced >= 0) ahead = tractOf(&phonemeTable[units[nextVoiced].phoneme], false, voice);

        switch (info->cls)
        {
            case CLS_SILENCE:
            {
                Segment* s = &segments[count++];
                memset(s, 0, sizeof(*s));
                s->samples = msToSamples((float)info->durationMs, sampleRate);
                s->start = s->end = self;
                s->stress = stress;
                s->pauseTone = (ph == PH_QUESTION) ? (signed char)1 : (ph == PH_FULLSTOP ? (signed char)-1 : (signed char)0);
                totalSamples += s->samples;
                break;
            }

            case CLS_VOWEL:
            case CLS_NASAL:
            case CLS_APPROXIMANT:
            {
                Segment* s = &segments[count++];
                memset(s, 0, sizeof(*s));
                s->samples = msToSamples((float)durationFor(info, stress, voice), sampleRate);
                s->av = info->amplitude * (stress == STRESS_REDUCED ? 0.85f : 1.0f);
                s->ah = voice->breathiness * 0.35f * s->av;
                s->start = self;
                s->end = selfEnd;
                s->stress = stress;
                totalSamples += s->samples;
                break;
            }

            case CLS_FRICATIVE:
            {
                Segment* s = &segments[count++];
                memset(s, 0, sizeof(*s));
                s->samples = msToSamples((float)durationFor(info, stress, voice), sampleRate);
                s->av = info->voiced ? info->amplitude : 0.0f;
                s->af = info->fricAmp;
                s->fricFreq = info->fricFreq * (0.5f + 0.5f * voice->formantScale);
                s->fricBW = info->fricBW;
                // A fricative's own tract shape matters less than the way
                // it pulls the neighbouring vowel, so it aims at the next
                // sound while it plays.
                s->start = self;
                s->end = (nextVoiced >= 0) ? ahead : self;
                s->stress = stress;
                totalSamples += s->samples;
                break;
            }

            case CLS_ASPIRATE:
            {
                // "h": breath through the shape of the vowel that follows.
                Segment* s = &segments[count++];
                memset(s, 0, sizeof(*s));
                s->samples = msToSamples((float)durationFor(info, stress, voice), sampleRate);
                s->ah = info->fricAmp;
                s->start = ahead;
                s->end = ahead;
                s->stress = stress;
                totalSamples += s->samples;
                break;
            }

            case CLS_STOP:
            case CLS_AFFRICATE:
            {
                // Closure: the mouth is shut. Voiceless stops fall
                // silent; voiced ones keep a faint low buzz.
                Segment* c = &segments[count++];
                memset(c, 0, sizeof(*c));
                c->samples = msToSamples((float)info->closureMs / (voice->rate > 0.1f ? voice->rate : 1.0f), sampleRate);
                c->av = info->voiced ? info->amplitude : 0.0f;
                c->start = self;
                c->end = self;
                c->stress = stress;
                totalSamples += c->samples;

                if (info->cls == CLS_STOP)
                {
                    // Burst: a short noise spike at the place the
                    // closure was made, already moving toward the next
                    // sound.
                    Segment* b = &segments[count++];
                    memset(b, 0, sizeof(*b));
                    b->samples = msToSamples((float)info->durationMs, sampleRate);
                    b->af = info->fricAmp;
                    b->fricFreq = info->fricFreq;
                    b->fricBW = info->fricBW;
                    b->start = self;
                    b->end = ahead;
                    b->burstDecay = true;
                    b->stress = stress;
                    totalSamples += b->samples;

                    if (info->aspirationMs > 0)
                    {
                        // Aspiration: breath through the next vowel's
                        // shape. This is most of what separates "pin"
                        // from "bin".
                        Segment* a = &segments[count++];
                        memset(a, 0, sizeof(*a));
                        a->samples = msToSamples((float)info->aspirationMs, sampleRate);
                        a->ah = info->voiced ? 0.10f : 0.30f;
                        a->start = ahead;
                        a->end = ahead;
                        a->stress = stress;
                        totalSamples += a->samples;
                    }
                }
                else
                {
                    // Affricate: the closure is released into frication.
                    Segment* f = &segments[count++];
                    memset(f, 0, sizeof(*f));
                    f->samples = msToSamples((float)info->durationMs, sampleRate);
                    f->af = info->fricAmp;
                    f->av = info->voiced ? info->amplitude : 0.0f;
                    f->fricFreq = info->fricFreq;
                    f->fricBW = info->fricBW;
                    f->start = self;
                    f->end = ahead;
                    f->stress = stress;
                    totalSamples += f->samples;
                }
                break;
            }
        }
    }

    // Where each segment starts, so pitch contours can be placed.
    int at = 0;
    for (int i = 0; i < count; i++)
    {
        segments[i].startSample = at;
        at += segments[i].samples;
    }

    // Split into phrases at the pauses, so pitch can fall into a full
    // stop and rise into a question mark.
    int phraseFirst = 0;
    for (int i = 0; i <= count; i++)
    {
        bool isBreak = (i == count);
        signed char tone = -1; // the end of an utterance falls, like a statement
        if (!isBreak && segments[i].av == 0.0f && segments[i].af == 0.0f && segments[i].ah == 0.0f &&
            segments[i].samples >= msToSamples(150.0f, sampleRate))
        {
            isBreak = true;
            tone = segments[i].pauseTone;
        }
        if (!isBreak) continue;

        int endSample = (i > phraseFirst) ? segments[i - 1].startSample + segments[i - 1].samples : 0;
        int startSample = (phraseFirst < count) ? segments[phraseFirst].startSample : 0;
        for (int k = phraseFirst; k < i; k++)
        {
            segments[k].phraseStart = startSample;
            segments[k].phraseEnd = endSample;
            segments[k].phraseTone = tone;
        }
        phraseFirst = i + 1;
    }

    *outTotalSamples = totalSamples;
    return count;
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

// How big a single pulse comes out of the glottal filter, measured
// rather than remembered: change the filter and this follows.
static float glottalPulseGain(const Resonator* shape)
{
    Resonator probe = *shape;
    resonatorReset(&probe);

    float peak = 0.0f;
    float input = 1.0f;
    for (int i = 0; i < 4096; i++)
    {
        float y = resonatorProcess(&probe, input);
        input = 0.0f;
        if (y > peak) peak = y;
    }
    return (peak > 1e-9f) ? (1.0f / peak) : 1.0f;
}

int synthesizeSpeechWithVoice(const SpeechUnit* units, int unitCount, short* outSamples, int maxSamples,
                              int sampleRate, const VoiceProfile* voice)
{
    if (units == NULL || unitCount <= 0 || outSamples == NULL || maxSamples <= 0) return 0;
    if (voice == NULL) voice = &saylaVoice;

    int totalSamples = 0;
    int segmentCount = planUtterance(units, unitCount, sampleRate, voice, &totalSamples);
    if (segmentCount <= 0 || totalSamples <= 0) return 0;

    Resonator glottal, f1, f2, f3, f4, fric;
    float rate = (float)sampleRate;

    // The glottal filter turns each pitch pulse into a rounded flow
    // pulse: without it the source is a click train and the voice buzzes.
    // A low-pass, not a resonance, or the voice would hum at the filter's
    // own frequency instead of the pitch.
    resonatorSetLowPass(&glottal, 90.0f, rate);
    resonatorReset(&glottal);

    // The glottal filter is normalized for unit gain at DC, but it is
    // fed single impulses, and one impulse comes out roughly a hundred
    // times smaller than a steady input would. Left uncorrected that
    // made the voice itself quieter than the breath noise mixed in
    // beside it, so vowels were mostly hiss: periodic energy sat at a
    // correlation of 0.1 where a real vowel is above 0.8. Measuring the
    // pulse the filter actually produces and scaling the source by it
    // puts the voice back in charge.
    float pulseGain = glottalPulseGain(&glottal);
    resonatorSetup(&f1, 500.0f, 80.0f, rate);
    resonatorSetup(&f2, 1500.0f, 110.0f, rate);
    resonatorSetup(&f3, 2500.0f, 170.0f, rate);
    resonatorSetup(&f4, 3600.0f * voice->formantScale, 250.0f, rate);
    resonatorSetBandPass(&fric, 4000.0f, 1200.0f, rate);
    resonatorReset(&fric);

    // Smoothing time constants: formants glide, levels fade in and out.
    float formantK = 1.0f - expf(-1.0f / (0.018f * rate)); // ~18 ms
    float levelK = 1.0f - expf(-1.0f / (0.007f * rate));   // ~7 ms

    float curF1 = 500.0f, curF2 = 1500.0f, curF3 = 2500.0f;
    float curB1 = 80.0f, curB2 = 110.0f, curB3 = 170.0f;
    float curAV = 0.0f, curAF = 0.0f, curAH = 0.0f;
    float curFricF = 4000.0f, curFricBW = 1200.0f;

    float pitchPhase = 0.0f;
    float periodJitter = 1.0f;
    float radiationPrev = 0.0f;
    int written = 0;
    int elapsed = 0;

    // Rendered at natural scale first, then leveled once at the end: the
    // quietest sounds (an "f", the closure of a "b") are thousands of
    // times weaker than a vowel, so scaling per sample into 16 bits as we
    // go would round them away.
    float* scratch = (float*)malloc(sizeof(float) * (size_t)maxSamples);
    if (scratch == NULL) return 0;

    for (int si = 0; si < segmentCount && written < maxSamples; si++)
    {
        const Segment* seg = &segments[si];
        int n = seg->samples;

        for (int s = 0; s < n && written < maxSamples; s++, elapsed++)
        {
            float t = (n > 1) ? (float)s / (float)(n - 1) : 1.0f;

            // Target formants for this instant, then a gentle glide
            // toward them: that glide is the coarticulation that joins
            // sounds into words.
            float tgtF1 = seg->start.f1 + (seg->end.f1 - seg->start.f1) * t;
            float tgtF2 = seg->start.f2 + (seg->end.f2 - seg->start.f2) * t;
            float tgtF3 = seg->start.f3 + (seg->end.f3 - seg->start.f3) * t;
            float tgtB1 = seg->start.b1 + (seg->end.b1 - seg->start.b1) * t;
            float tgtB2 = seg->start.b2 + (seg->end.b2 - seg->start.b2) * t;
            float tgtB3 = seg->start.b3 + (seg->end.b3 - seg->start.b3) * t;

            curF1 += (tgtF1 - curF1) * formantK;
            curF2 += (tgtF2 - curF2) * formantK;
            curF3 += (tgtF3 - curF3) * formantK;
            curB1 += (tgtB1 - curB1) * formantK;
            curB2 += (tgtB2 - curB2) * formantK;
            curB3 += (tgtB3 - curB3) * formantK;

            float burstEnvelope = 1.0f;
            if (seg->burstDecay) burstEnvelope = expf(-6.0f * t);

            curAV += (seg->av - curAV) * levelK;
            curAF += (seg->af * burstEnvelope - curAF) * (seg->burstDecay ? 1.0f : levelK);
            curAH += (seg->ah - curAH) * levelK;
            if (seg->fricFreq > 0.0f)
            {
                curFricF += (seg->fricFreq - curFricF) * levelK;
                curFricBW += (seg->fricBW - curFricBW) * levelK;
            }

            if ((elapsed % SYNTH_PARAM_UPDATE) == 0)
            {
                resonatorSetCoefficients(&f1, curF1, curB1, rate);
                resonatorSetCoefficients(&f2, curF2, curB2, rate);
                resonatorSetCoefficients(&f3, curF3, curB3, rate);
                resonatorSetBandPass(&fric, curFricF, curFricBW, rate);
            }

            // ---- Pitch ------------------------------------------------
            float progress = (float)elapsed / (float)totalSamples;
            float f0 = voice->f0Start + (voice->f0End - voice->f0Start) * progress;
            if (seg->stress == STRESS_PRIMARY) f0 *= 1.0f + voice->f0StressBoost;
            else if (seg->stress == STRESS_REDUCED) f0 *= 1.0f - voice->f0StressBoost * 0.4f;

            // Fall into a full stop, rise into a question mark, over the
            // last part of the phrase.
            if (seg->phraseTone != 0 && seg->phraseEnd > seg->phraseStart)
            {
                float phraseLen = (float)(seg->phraseEnd - seg->phraseStart);
                float intoPhrase = (float)(elapsed - seg->phraseStart) / (phraseLen > 1.0f ? phraseLen : 1.0f);
                if (intoPhrase > 0.7f && intoPhrase <= 1.0f)
                {
                    float k = (intoPhrase - 0.7f) / 0.3f;
                    f0 *= (seg->phraseTone < 0) ? (1.0f - 0.18f * k) : (1.0f + 0.22f * k);
                }
            }
            if (f0 < 60.0f) f0 = 60.0f;

            // ---- Source ----------------------------------------------
            float voicedSource = 0.0f;
            if (curAV > 0.0005f)
            {
                float period = rate / (f0 * periodJitter);
                pitchPhase += 1.0f;
                if (pitchPhase >= period)
                {
                    pitchPhase -= period;
                    voicedSource = pulseGain;
                    // A little wobble each period: a perfectly regular
                    // pitch is the other half of sounding like a machine.
                    periodJitter = 1.0f + 0.012f * noiseSample();
                }
            }
            else
            {
                pitchPhase = 0.0f;
            }

            float glottalFlow = resonatorProcess(&glottal, voicedSource) * curAV * SYNTH_VOICED_GAIN;
            float breath = noiseSample() * curAH * SYNTH_BREATH_GAIN;

            float cascadeIn = glottalFlow + breath;
            float tract = resonatorProcess(&f1, cascadeIn);
            tract = resonatorProcess(&f2, tract);
            tract = resonatorProcess(&f3, tract);
            tract = resonatorProcess(&f4, tract);

            // A narrow noise band rings louder than a wide one for the
            // same input, so the band's width is divided back out: that
            // keeps "s" (narrow, high) and "f" (wide, quiet) in the same
            // loudness relationship they have in a real voice.
            float bandGain = 1.0f / sqrtf(curFricBW / 1000.0f);
            float frication = resonatorProcess(&fric, noiseSample()) * curAF * SYNTH_FRICATION_GAIN * bandGain;

            float mixed = tract + frication;

            // Lips: radiating from the mouth differentiates the signal.
            float radiated = mixed - radiationPrev;
            radiationPrev = mixed;

            scratch[written++] = radiated;
        }
    }

    // One overall level pass, so a short word and a long sentence come
    // out equally loud and neither clips.
    float peak = 1e-9f;
    for (int i = 0; i < written; i++)
    {
        float v = scratch[i] < 0.0f ? -scratch[i] : scratch[i];
        if (v > peak) peak = v;
    }
    float gain = SYNTH_PEAK / peak;
    for (int i = 0; i < written; i++)
    {
        float v = scratch[i] * gain;
        if (v > 32000.0f) v = 32000.0f;
        if (v < -32000.0f) v = -32000.0f;
        outSamples[i] = (short)v;
    }

    free(scratch);
    return written;
}

int synthesizeSpeech(const SpeechUnit* units, int unitCount, short* outSamples, int maxSamples, int sampleRate)
{
    return synthesizeSpeechWithVoice(units, unitCount, outSamples, maxSamples, sampleRate, &saylaVoice);
}
