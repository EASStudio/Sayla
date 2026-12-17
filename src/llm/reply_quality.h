#pragma once

// Scores how usable a generated reply looks, so engine.c can choose the
// best of several drafts and refuse to show one that reads as noise.
//
// Every part is a number from 0 to 1:
// - lexicon:      share of words that are real words from Sayla's corpora
//                 (a garbled fragment like "dition-5ur" isn't)
// - confidence:   how probable the network found its own tokens
// - repetition:   1 minus the share of repeated word triples
// - completeness: ends like a finished sentence (or a code block)
// - grounding:    word overlap with the knowledge base answer it was
//                 steered by (only when there is one)
//
// This is still a heuristic, not a judge of truth: a fluent, well-formed
// but wrong sentence can score well. That's why a strong knowledge base
// match also requires the draft to agree with the stored answer.

typedef struct
{
    double lexicon;
    double confidence;
    double repetition;
    double completeness;
    double grounding;   // -1 when there was no reference answer
    double total;
} ReplyQuality;

// meanLogProb: average natural-log probability the model gave each
// generated token (<= 0). reference may be NULL.
ReplyQuality scoreReply(const char* text, double meanLogProb, const char* reference);

// Word-level F1 overlap of the content words of a and b (0..1).
double contentOverlap(const char* a, const char* b);

// Cuts text after its last complete sentence if it trails off mid-sentence
// (and at least one complete sentence exists). Leaves code alone.
void trimToCompleteSentence(char* text);
