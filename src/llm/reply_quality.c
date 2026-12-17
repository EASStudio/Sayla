// Module includes
#include "reply_quality.h"
#include "knowledge.h"

// Core includes
#include <ctype.h>
#include <math.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>

#define MAX_WORDS 256

typedef struct
{
    char text[32];
    int len;
} QWord;

static int extractWords(const char* text, QWord* out, int maxOut)
{
    int n = 0;
    const char* p = text;
    while (*p && n < maxOut)
    {
        while (*p && !isalnum((unsigned char)*p)) p++;
        if (!*p) break;
        int len = 0;
        while (*p && (isalnum((unsigned char)*p) || *p == '\''))
        {
            if (*p != '\'' && len < (int)sizeof(out[n].text) - 1)
                out[n].text[len++] = (char)tolower((unsigned char)*p);
            p++;
        }
        out[n].text[len] = '\0';
        out[n].len = len;
        if (len > 0) n++;
    }
    return n;
}

static bool isCommonWord(const char* w)
{
    static const char* common[] = {
        "a", "an", "the", "is", "are", "was", "be", "to", "of", "in", "on", "for", "and", "or",
        "it", "its", "as", "at", "by", "with", "that", "this", "which", "from", "can", "you",
        "your", "so", "if", "when", "then", "than", "into", "not", "no", "do", "does", "has",
        "have", "each", "every", "one", "two", "like", "also", "more", "most", "such", "use"
    };
    for (size_t i = 0; i < sizeof(common) / sizeof(common[0]); i++)
        if (strcmp(common[i], w) == 0) return true;
    return false;
}

static bool looksLikeCode(const char* text)
{
    return strchr(text, ';') != NULL || strchr(text, '{') != NULL ||
           strstr(text, "def ") != NULL || strstr(text, "print(") != NULL ||
           strstr(text, "#include") != NULL;
}

double contentOverlap(const char* a, const char* b)
{
    static QWord wa[MAX_WORDS], wb[MAX_WORDS];
    int na = extractWords(a, wa, MAX_WORDS);
    int nb = extractWords(b, wb, MAX_WORDS);

    int contentA = 0, contentB = 0, matchA = 0, matchB = 0;
    for (int i = 0; i < na; i++)
    {
        if (isCommonWord(wa[i].text)) continue;
        contentA++;
        for (int j = 0; j < nb; j++)
            if (strcmp(wa[i].text, wb[j].text) == 0) { matchA++; break; }
    }
    for (int j = 0; j < nb; j++)
    {
        if (isCommonWord(wb[j].text)) continue;
        contentB++;
        for (int i = 0; i < na; i++)
            if (strcmp(wa[i].text, wb[j].text) == 0) { matchB++; break; }
    }

    if (contentA == 0 || contentB == 0) return 0.0;
    double precision = (double)matchA / contentA;
    double recall = (double)matchB / contentB;
    if (precision + recall <= 0.0) return 0.0;
    return 2.0 * precision * recall / (precision + recall);
}

ReplyQuality scoreReply(const char* text, double meanLogProb, const char* reference)
{
    static QWord words[MAX_WORDS];
    ReplyQuality q;
    int n = extractWords(text, words, MAX_WORDS);

    // Lexicon: numbers count as fine; a word must be known and not glued
    // to digits (e.g. "5ur").
    int known = 0;
    for (int i = 0; i < n; i++)
    {
        const char* w = words[i].text;
        bool allDigits = true, anyDigit = false, anyAlpha = false;
        for (const char* c = w; *c; c++)
        {
            if (isdigit((unsigned char)*c)) anyDigit = true; else { allDigits = false; anyAlpha = true; }
        }
        if (allDigits) { known++; continue; }
        if (anyDigit && anyAlpha && words[i].len > 3) continue; // "5ur", "ubtraction2"
        if (isKnownWord(w, words[i].len)) known++;
    }
    q.lexicon = (n > 0) ? (double)known / n : 0.0;
    if (n < 3) q.lexicon *= 0.5; // a one- or two-word "reply" is rarely an answer

    // Confidence: mean log-prob of -0.5 -> ~0.88, -2 -> 0.5, -4 or below -> 0.
    q.confidence = (meanLogProb + 4.0) / 4.0;
    if (q.confidence < 0.0) q.confidence = 0.0;
    if (q.confidence > 1.0) q.confidence = 1.0;

    // Repetition over word triples.
    int triples = 0, repeats = 0;
    for (int i = 2; i < n; i++)
    {
        triples++;
        for (int j = 2; j < i; j++)
        {
            if (strcmp(words[i].text, words[j].text) == 0 &&
                strcmp(words[i - 1].text, words[j - 1].text) == 0 &&
                strcmp(words[i - 2].text, words[j - 2].text) == 0)
            {
                repeats++;
                break;
            }
        }
    }
    q.repetition = (triples > 0) ? 1.0 - (double)repeats / triples : 1.0;

    // Completeness.
    int len = (int)strlen(text);
    while (len > 0 && isspace((unsigned char)text[len - 1])) len--;
    char last = len > 0 ? text[len - 1] : '\0';
    if (looksLikeCode(text)) q.completeness = (last == ';' || last == '}' || last == ')' || last == '.') ? 1.0 : 0.6;
    else q.completeness = (last == '.' || last == '!' || last == '?') ? 1.0 : 0.3;

    if (reference != NULL)
    {
        q.grounding = contentOverlap(text, reference);
        q.total = 0.25 * q.lexicon + 0.15 * q.confidence + 0.10 * q.repetition +
                  0.10 * q.completeness + 0.40 * q.grounding;
    }
    else
    {
        q.grounding = -1.0;
        q.total = 0.45 * q.lexicon + 0.30 * q.confidence + 0.15 * q.repetition + 0.10 * q.completeness;
    }
    return q;
}

void trimToCompleteSentence(char* text)
{
    if (looksLikeCode(text)) return;

    int len = (int)strlen(text);
    while (len > 0 && isspace((unsigned char)text[len - 1])) text[--len] = '\0';
    if (len == 0) return;

    char last = text[len - 1];
    if (last == '.' || last == '!' || last == '?') return;

    // Find the last sentence end that is followed by a space (so "3.14" or
    // "e.g" in the middle don't count).
    for (int i = len - 2; i > 0; i--)
    {
        if ((text[i] == '.' || text[i] == '!' || text[i] == '?') && text[i + 1] == ' ')
        {
            text[i + 1] = '\0';
            return;
        }
    }
}
