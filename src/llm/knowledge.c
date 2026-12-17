// Module includes
#include "knowledge.h"

// Core includes
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

// ---- Small string -> int hash map -------------------------------------------

typedef struct
{
    char** keys;
    int* values;
    unsigned int capacity; // power of two
    int count;
} StringMap;

static uint32_t hashString(const char* s, int len)
{
    uint32_t h = 2166136261u; // FNV-1a
    for (int i = 0; i < len; i++)
    {
        h ^= (unsigned char)s[i];
        h *= 16777619u;
    }
    return h;
}

static void mapFree(StringMap* m)
{
    if (m->keys)
    {
        for (unsigned int i = 0; i < m->capacity; i++) free(m->keys[i]);
    }
    free(m->keys);
    free(m->values);
    memset(m, 0, sizeof(*m));
}

static bool mapGrow(StringMap* m)
{
    unsigned int newCap = m->capacity ? m->capacity * 2 : 1024;
    char** keys = (char**)calloc(newCap, sizeof(char*));
    int* values = (int*)calloc(newCap, sizeof(int));
    if (!keys || !values) { free(keys); free(values); return false; }

    for (unsigned int i = 0; i < m->capacity; i++)
    {
        if (!m->keys[i]) continue;
        unsigned int idx = hashString(m->keys[i], (int)strlen(m->keys[i])) & (newCap - 1);
        while (keys[idx]) idx = (idx + 1) & (newCap - 1);
        keys[idx] = m->keys[i];
        values[idx] = m->values[i];
    }

    free(m->keys);
    free(m->values);
    m->keys = keys;
    m->values = values;
    m->capacity = newCap;
    return true;
}

// Returns the value for key[0..len), or -1.
static int mapGet(const StringMap* m, const char* key, int len)
{
    if (m->capacity == 0) return -1;
    unsigned int idx = hashString(key, len) & (m->capacity - 1);
    while (m->keys[idx])
    {
        if ((int)strlen(m->keys[idx]) == len && memcmp(m->keys[idx], key, (size_t)len) == 0)
            return m->values[idx];
        idx = (idx + 1) & (m->capacity - 1);
    }
    return -1;
}

// Inserts key with value if absent; returns the stored value.
static int mapPut(StringMap* m, const char* key, int len, int value)
{
    int existing = mapGet(m, key, len);
    if (existing >= 0) return existing;

    if ((unsigned int)(m->count + 1) * 2 > m->capacity && !mapGrow(m)) return -1;

    unsigned int idx = hashString(key, len) & (m->capacity - 1);
    while (m->keys[idx]) idx = (idx + 1) & (m->capacity - 1);

    char* copy = (char*)malloc((size_t)len + 1);
    if (!copy) return -1;
    memcpy(copy, key, (size_t)len);
    copy[len] = '\0';

    m->keys[idx] = copy;
    m->values[idx] = value;
    m->count++;
    return value;
}

// ---- State -----------------------------------------------------------------

static KnowledgeEntry* entries = NULL;
static int entryCount = 0;
static int entryCapacity = 0;

static StringMap termIds;       // term text -> term id
static char** termText = NULL;  // term id -> text (for fuzzy matching)
static int* termDocFreq = NULL; // term id -> number of entries whose question or answer has it
static int termCount = 0;
static int termCapacity = 0;

static StringMap lexicon;       // plain lowercase words seen anywhere

// ---- Text normalization ---------------------------------------------------

static const char* STOPWORDS[] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in",
    "on", "for", "and", "or", "what", "whats", "how", "why", "does", "do", "did", "can",
    "could", "would", "should", "will", "you", "me", "i", "my", "your", "it", "its", "this",
    "that", "these", "those", "tell", "explain", "about", "please", "with", "as", "at", "by",
    "from", "which", "who", "when", "where", "there", "their", "give", "show", "describe",
    "define", "mean", "means", "some", "any", "we", "us", "our", "they", "them", "if", "so",
    "just", "really", "actually", "hey", "hi", "hello", "s", "t", "im", "dont", "into", "than",
    "then", "get", "got", "like", "way", "use", "used", "using", "need", "want", "know",
    "have", "has", "had", "something", "anything", "thing", "things", "lot", "lots",
    "quick", "quickly", "simple", "simply", "question", "answer", "okay", "ok", "also",
    "definition", "meaning", "example", "examples", "explanation",
    "more", "else", "again", "further", "detail", "details", "elaborate", "continue"
};

static bool isStopword(const char* w, int len)
{
    for (size_t i = 0; i < sizeof(STOPWORDS) / sizeof(STOPWORDS[0]); i++)
    {
        if ((int)strlen(STOPWORDS[i]) == len && memcmp(STOPWORDS[i], w, (size_t)len) == 0)
            return true;
    }
    return false;
}

// Light suffix stripping so "equations"/"equation", "bodies"/"body",
// "dividing"/"divide" and "strings"/"string" meet. Applied identically to
// documents and queries, so it only has to be consistent, not
// linguistically perfect. The rules run in order: plural, then -ing/-ed,
// then a final silent e.
static int stem(char* w, int len)
{
    if (len > 4 && strncmp(w + len - 3, "ies", 3) == 0) { w[len - 3] = 'y'; len -= 2; }
    else if (len > 4 && (strncmp(w + len - 4, "ches", 4) == 0 || strncmp(w + len - 4, "shes", 4) == 0 ||
                         strncmp(w + len - 3, "ses", 3) == 0 || strncmp(w + len - 3, "xes", 3) == 0))
        len -= 2;
    else if (len > 3 && w[len - 1] == 's' && w[len - 2] != 's' && w[len - 2] != 'u' && w[len - 2] != 'i')
        len -= 1;

    if (len > 5 && strncmp(w + len - 3, "ing", 3) == 0) len -= 3;
    else if (len > 4 && strncmp(w + len - 2, "ed", 2) == 0) len -= 2;

    if (len > 3 && w[len - 1] == 'e') len -= 1;
    w[len] = '\0';
    return len;
}

// A few everyday ways of asking for the same thing. Applied to single
// (lowercase, unstemmed) words before stemming; the replacement may be
// two words.
static const struct { const char* from; const char* to; } SYNONYMS[] = {
    { "fast", "speed" },        { "faster", "speed" },      { "segfault", "segmentation fault" },
    { "segfaults", "segmentation fault" },                  { "dict", "dictionary" },
    { "dicts", "dictionary" },  { "func", "function" },     { "funcs", "function" },
    { "var", "variable" },      { "vars", "variable" },     { "arr", "array" },
    { "len", "length" },        { "deallocate", "free" },   { "dealloc", "free" },
    { "sqrt", "square root" },  { "avg", "average" },       { "eqn", "equation" },
    { "calc", "calculate" },    { "maths", "math" },        { "mathematics", "math" },
    { "program", "code" },      { "programming", "code" },  { "coding", "code" },
};

static const char* synonymFor(const char* w, int len)
{
    for (size_t i = 0; i < sizeof(SYNONYMS) / sizeof(SYNONYMS[0]); i++)
    {
        if ((int)strlen(SYNONYMS[i].from) == len && memcmp(SYNONYMS[i].from, w, (size_t)len) == 0)
            return SYNONYMS[i].to;
    }
    return NULL;
}

typedef struct
{
    char text[48];
    int len;
    bool stop; // a stopword (checked before stemming)
} Word;

// Splits text into lowercase words. "c++" becomes "cpp" and "c#" "csharp",
// so those survive punctuation stripping. Returns the number of words.
static int splitWords(const char* text, Word* out, int maxWords, bool applyStem)
{
    int count = 0;
    const char* p = text;

    while (*p && count < maxWords)
    {
        while (*p && !isalnum((unsigned char)*p))
        {
            // "x^2" means "x squared" (the corpora use both).
            if (applyStem && p[0] == '^' && (p[1] == '2' || p[1] == '3') && !isdigit((unsigned char)p[2])) break;
            p++;
        }
        if (!*p) break;

        Word w;
        if (*p == '^')
        {
            strcpy(w.text, p[1] == '2' ? "squared" : "cubed");
            w.len = stem(w.text, (int)strlen(w.text));
            w.stop = false;
            out[count++] = w;
            p += 2;
            continue;
        }

        w.len = 0;
        while (*p && (isalnum((unsigned char)*p) || *p == '\''))
        {
            if (*p != '\'' && w.len < (int)sizeof(w.text) - 6)
                w.text[w.len++] = (char)tolower((unsigned char)*p);
            p++;
        }

        if (p[0] == '+' && p[1] == '+') { memcpy(w.text + w.len, "pp", 2); w.len += 2; p += 2; }
        else if (p[0] == '#' && w.len == 1 && w.text[0] == 'c') { memcpy(w.text + w.len, "sharp", 5); w.len += 5; p += 1; }

        w.text[w.len] = '\0';
        if (w.len == 0) continue;
        w.stop = isStopword(w.text, w.len);
        if (!applyStem || w.stop)
        {
            out[count++] = w;
            continue;
        }

        const char* synonym = synonymFor(w.text, w.len);
        if (synonym == NULL)
        {
            w.len = stem(w.text, w.len);
            out[count++] = w;
            continue;
        }
        // Expand, one word at a time.
        const char* q = synonym;
        while (*q && count < maxWords)
        {
            Word part;
            part.len = 0;
            while (*q && *q != ' ' && part.len < (int)sizeof(part.text) - 1) part.text[part.len++] = *q++;
            while (*q == ' ') q++;
            part.text[part.len] = '\0';
            part.stop = false;
            part.len = stem(part.text, part.len);
            out[count++] = part;
        }
    }
    return count;
}

char* normalizeKnowledgeText(const char* text, char* out, int outSize)
{
    int o = 0;
    bool pendingSpace = false;
    if (outSize <= 0) return out;

    for (const char* p = text; *p && o < outSize - 1; p++)
    {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '+' || c == '#')
        {
            if (pendingSpace && o > 0 && o < outSize - 1) out[o++] = ' ';
            pendingSpace = false;
            if (o < outSize - 1) out[o++] = (char)tolower(c);
        }
        else if (c != '\'')
        {
            pendingSpace = true;
        }
    }
    out[o] = '\0';
    return out;
}

// ---- Term bookkeeping ----------------------------------------------------------

static int termIdFor(const char* text, int len, bool create)
{
    int id = mapGet(&termIds, text, len);
    if (id >= 0 || !create) return id;

    if (termCount == termCapacity)
    {
        int newCap = termCapacity ? termCapacity * 2 : 4096;
        char** t = (char**)realloc(termText, sizeof(char*) * (size_t)newCap);
        if (!t) return -1;
        termText = t;
        int* df = (int*)realloc(termDocFreq, sizeof(int) * (size_t)newCap);
        if (!df) return -1;
        termDocFreq = df;
        termCapacity = newCap;
    }

    id = termCount;
    if (mapPut(&termIds, text, len, id) < 0) return -1;
    termText[id] = (char*)malloc((size_t)len + 1);
    if (!termText[id]) return -1;
    memcpy(termText[id], text, (size_t)len);
    termText[id][len] = '\0';
    termDocFreq[id] = 0;
    termCount++;
    return id;
}

typedef struct
{
    int id;
    float weight;
    float credit; // 1 for an exact term, less for a typo-corrected one
} TermWeight;

#define MAX_TERMS_PER_TEXT 512

// Score weights (see searchKnowledge). Tunable in the retrieval test build.
#ifdef KNOWLEDGE_TUNING
float kbWeightQuestion = 0.40f, kbWeightCoverage = 0.25f, kbWeightQueryCoverage = 0.25f, kbWeightAnswer = 0.10f;
float kbQueryPairAmount = 0.7f;
float kbSkipPairFactor = 0.5f;
float kbUnknownWordAmount = 0.75f;
#define KB_UNKNOWN_WORD_AMOUNT kbUnknownWordAmount
#define KB_SKIP_PAIR_FACTOR kbSkipPairFactor
#define KB_W_QUESTION kbWeightQuestion
#define KB_W_COVERAGE kbWeightCoverage
#define KB_W_QUERY_COVERAGE kbWeightQueryCoverage
#define KB_W_ANSWER kbWeightAnswer
#define KB_QUERY_PAIR_AMOUNT kbQueryPairAmount
#else
#define KB_W_QUESTION 0.40f
#define KB_W_COVERAGE 0.25f
#define KB_W_QUERY_COVERAGE 0.25f
#define KB_W_ANSWER 0.10f
#define KB_QUERY_PAIR_AMOUNT 0.7f
#define KB_SKIP_PAIR_FACTOR 0.5f
#define KB_UNKNOWN_WORD_AMOUNT 0.75f
#endif


// Collects (term id, raw count) for words and adjacent-word pairs.
static int collectTerms(const char* text, TermWeight* out, int maxOut, bool create, bool fuzzy);

static int levenshtein(const char* a, int aLen, const char* b, int bLen)
{
    static int prev[64], cur[64];
    if (aLen > 63) aLen = 63;
    if (bLen > 63) bLen = 63;
    for (int j = 0; j <= bLen; j++) prev[j] = j;
    for (int i = 1; i <= aLen; i++)
    {
        cur[0] = i;
        for (int j = 1; j <= bLen; j++)
        {
            int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            int best = prev[j] + 1;
            if (cur[j - 1] + 1 < best) best = cur[j - 1] + 1;
            if (prev[j - 1] + cost < best) best = prev[j - 1] + cost;
            cur[j] = best;
        }
        memcpy(prev, cur, sizeof(int) * (size_t)(bLen + 1));
    }
    return prev[bLen];
}

// Nearest known single-word term within a small edit distance, or -1.
static int fuzzyTermId(const char* word, int len)
{
    if (len < 4) return -1;
    int maxDist = (len >= 8) ? 2 : 1;
    int best = -1;
    int bestDist = maxDist + 1;
    int bestDf = -1;

    for (int id = 0; id < termCount; id++)
    {
        const char* t = termText[id];
        if (strchr(t, '_') != NULL) continue; // skip word pairs
        int tl = (int)strlen(t);
        if (abs(tl - len) > maxDist) continue;
        if (t[0] != word[0] && len < 6) continue; // short words: first letter must match
        int d = levenshtein(word, len, t, tl);
        if (d < bestDist || (d == bestDist && termDocFreq[id] > bestDf))
        {
            best = id;
            bestDist = d;
            bestDf = termDocFreq[id];
        }
    }
    return (bestDist <= maxDist) ? best : -1;
}

static int addTerm(TermWeight* out, int count, int maxOut, int id, float amount)
{
    if (id == -1) return count;
    float credit = amount < 1.0f ? amount : 1.0f;
    for (int i = 0; i < count; i++)
    {
        if (out[i].id == id)
        {
            out[i].weight += amount;
            if (credit > out[i].credit) out[i].credit = credit;
            return count;
        }
    }
    if (count >= maxOut) return count;
    out[count].id = id;
    out[count].weight = amount;
    out[count].credit = credit;
    return count + 1;
}

// Query words the knowledge base has never seen get ids below this, so
// they weigh on the query's length (a question that is mostly about
// something unknown shouldn't match on its one familiar word) but never
// match anything.
#define UNKNOWN_TERM_BASE -2

static int collectTerms(const char* text, TermWeight* out, int maxOut, bool create, bool fuzzy)
{
    static Word words[MAX_TERMS_PER_TEXT];
    int n = splitWords(text, words, MAX_TERMS_PER_TEXT, true);
    int count = 0;
    int unknownCount = 0;

    // Pairs: each word with the previous non-stopword, and (at a lower
    // weight) with the one before that, so "divide two fractions" still
    // meets "divide fractions". A stopword ends the run.
    int prevKept = -1;
    int prevKept2 = -1;
    for (int i = 0; i < n; i++)
    {
        Word* w = &words[i];
        if (w->stop) { prevKept = -1; prevKept2 = -1; continue; }

        int id = termIdFor(w->text, w->len, create);
        float amount = 1.0f;
        if (id < 0 && fuzzy)
        {
            id = fuzzyTermId(w->text, w->len);
            amount = 0.8f; // a corrected typo counts a little less
        }
        if (id < 0 && !create && w->len >= 2)
        {
            // Unknown words count a little less than known ones: typos that
            // fuzzy matching missed shouldn't sink an otherwise good match.
            id = UNKNOWN_TERM_BASE - unknownCount++;
            amount = KB_UNKNOWN_WORD_AMOUNT;
        }
        count = addTerm(out, count, maxOut, id, amount);

        float pairAmount = create ? 1.5f : KB_QUERY_PAIR_AMOUNT;
        if (prevKept >= 0)
        {
            char pair[100];
            int len = snprintf(pair, sizeof(pair), "%s_%s", words[prevKept].text, w->text);
            if (len > 0 && len < (int)sizeof(pair))
                count = addTerm(out, count, maxOut, termIdFor(pair, len, create), pairAmount);
        }
        if (prevKept2 >= 0 && KB_SKIP_PAIR_FACTOR > 0.0f)
        {
            char pair[100];
            int len = snprintf(pair, sizeof(pair), "%s_%s", words[prevKept2].text, w->text);
            if (len > 0 && len < (int)sizeof(pair))
                count = addTerm(out, count, maxOut, termIdFor(pair, len, create), pairAmount * KB_SKIP_PAIR_FACTOR);
        }
        prevKept2 = prevKept;
        prevKept = i;
    }
    return count;
}

// TF-IDF weights, normalized to unit length.
static void weighTerms(TermWeight* terms, int count)
{
    double norm = 0.0;
    double n = (double)(entryCount > 0 ? entryCount : 1);
    for (int i = 0; i < count; i++)
    {
        double df = terms[i].id >= 0 ? (double)termDocFreq[terms[i].id] : 1.0;
        double idf = log(1.0 + n / (df > 0 ? df : 1.0));
        double tf = 1.0 + log((double)terms[i].weight > 1.0 ? (double)terms[i].weight : 1.0);
        if (terms[i].weight < 1.0f) tf = terms[i].weight; // fuzzy or pair fractions
        double wgt = tf * idf;
        terms[i].weight = (float)wgt;
        norm += wgt * wgt;
    }
    norm = sqrt(norm);
    if (norm <= 0.0) return;
    for (int i = 0; i < count; i++) terms[i].weight = (float)(terms[i].weight / norm);
}

static int compareTermId(const void* a, const void* b)
{
    return ((const TermWeight*)a)->id - ((const TermWeight*)b)->id;
}

static void storeVector(TermWeight* terms, int count, int** outIds, float** outWeights, int* outCount)
{
    qsort(terms, (size_t)count, sizeof(TermWeight), compareTermId);
    free(*outIds);
    free(*outWeights);
    *outIds = (int*)malloc(sizeof(int) * (size_t)(count > 0 ? count : 1));
    *outWeights = (float*)malloc(sizeof(float) * (size_t)(count > 0 ? count : 1));
    *outCount = 0;
    if (!*outIds || !*outWeights) return;
    for (int i = 0; i < count; i++)
    {
        (*outIds)[i] = terms[i].id;
        (*outWeights)[i] = terms[i].weight;
    }
    *outCount = count;
}

static void addToLexicon(const char* text)
{
    static Word words[4096];
    const char* p = text;

    // splitWords handles at most 4096 words per call, so walk long texts in pieces.
    while (*p)
    {
        const char* chunkEnd = p;
        int approxWords = 0;
        while (*chunkEnd && approxWords < 4000)
        {
            if (*chunkEnd == ' ' || *chunkEnd == '\n') approxWords++;
            chunkEnd++;
        }

        size_t chunkLen = (size_t)(chunkEnd - p);
        char* chunk = (char*)malloc(chunkLen + 1);
        if (!chunk) return;
        memcpy(chunk, p, chunkLen);
        chunk[chunkLen] = '\0';

        int n = splitWords(chunk, words, 4096, false);
        for (int i = 0; i < n; i++)
            mapPut(&lexicon, words[i].text, words[i].len, 1);

        free(chunk);
        p = chunkEnd;
    }
}

// ---- Public API ------------------------------------------------------------------

void initKnowledgeBase(void)
{
    freeKnowledgeBase();
}

static void freeEntry(KnowledgeEntry* e)
{
    free(e->question);
    free(e->answer);
    free(e->questionTerms);
    free(e->questionWeights);
    free(e->answerTerms);
    free(e->answerWeights);
    free(e->normalizedQuestion);
    for (int k = 0; k < KNOWLEDGE_MAX_TOKENIZERS; k++) free(e->answerTokens[k]);
    memset(e, 0, sizeof(*e));
}

void freeKnowledgeBase(void)
{
    for (int i = 0; i < entryCount; i++) freeEntry(&entries[i]);
    free(entries);
    entries = NULL;
    entryCount = entryCapacity = 0;

    for (int i = 0; i < termCount; i++) free(termText[i]);
    free(termText);
    free(termDocFreq);
    termText = NULL;
    termDocFreq = NULL;
    termCount = termCapacity = 0;

    mapFree(&termIds);
    mapFree(&lexicon);
}

static char* trimmedCopy(const char* start, const char* end)
{
    while (start < end && isspace((unsigned char)*start)) start++;
    while (end > start && isspace((unsigned char)end[-1])) end--;
    size_t len = (size_t)(end - start);
    char* s = (char*)malloc(len + 1);
    if (!s) return NULL;

    // Drop carriage returns (corpus files use \r\n on Windows).
    size_t o = 0;
    for (size_t i = 0; i < len; i++)
        if (start[i] != '\r') s[o++] = start[i];
    s[o] = '\0';
    return s;
}

static bool appendEntry(char* question, char* answer, int domain, KnowledgeSource source)
{
    if (entryCount == entryCapacity)
    {
        int newCap = entryCapacity ? entryCapacity * 2 : 1024;
        KnowledgeEntry* grown = (KnowledgeEntry*)realloc(entries, sizeof(KnowledgeEntry) * (size_t)newCap);
        if (!grown) return false;
        entries = grown;
        entryCapacity = newCap;
    }

    KnowledgeEntry* e = &entries[entryCount];
    memset(e, 0, sizeof(*e));
    e->question = question;
    e->answer = answer;
    e->domain = domain;
    e->source = source;

    char norm[512];
    normalizeKnowledgeText(question, norm, sizeof(norm));
    e->normalizedQuestion = (char*)malloc(strlen(norm) + 1);
    if (e->normalizedQuestion) strcpy(e->normalizedQuestion, norm);

    entryCount++;
    addToLexicon(question);
    addToLexicon(answer);
    return true;
}

int addKnowledgeFromCorpusText(const char* text, int domain, KnowledgeSource source)
{
    int added = 0;
    const char* p = text;

    while ((p = strstr(p, "User:")) != NULL)
    {
        // Must start a line.
        if (p != text && p[-1] != '\n') { p += 5; continue; }

        const char* qStart = p + 5;
        const char* qEnd = strchr(qStart, '\n');
        if (!qEnd) break;

        const char* a = qEnd + 1;
        if (strncmp(a, "Assistant:", 10) != 0) { p = qEnd; continue; }
        const char* aStart = a + 10;

        // The answer runs until a blank line or the next "User:" line.
        const char* aEnd = aStart;
        while (*aEnd)
        {
            const char* nl = strchr(aEnd, '\n');
            if (!nl) { aEnd += strlen(aEnd); break; }
            const char* next = nl + 1;
            const char* scan = next;
            while (*scan == '\r' || *scan == ' ' || *scan == '\t') scan++;
            if (*scan == '\n' || *scan == '\0' || strncmp(next, "User:", 5) == 0)
            {
                aEnd = nl;
                break;
            }
            aEnd = next;
        }

        char* question = trimmedCopy(qStart, qEnd);
        char* answer = trimmedCopy(aStart, aEnd);
        if (question && answer && question[0] && answer[0] && appendEntry(question, answer, domain, source))
        {
            added++;
        }
        else
        {
            free(question);
            free(answer);
        }
        p = aEnd;
    }
    return added;
}

void addKnowledgeLexiconText(const char* text)
{
    addToLexicon(text);
}

static void indexEntry(KnowledgeEntry* e)
{
    static TermWeight terms[MAX_TERMS_PER_TEXT];

    int qn = collectTerms(e->question, terms, MAX_TERMS_PER_TEXT, true, false);
    weighTerms(terms, qn);
    storeVector(terms, qn, &e->questionTerms, &e->questionWeights, &e->questionTermCount);

    int an = collectTerms(e->answer, terms, MAX_TERMS_PER_TEXT, true, false);
    weighTerms(terms, an);
    storeVector(terms, an, &e->answerTerms, &e->answerWeights, &e->answerTermCount);
}

void rebuildKnowledgeIndex(void)
{
    static TermWeight terms[MAX_TERMS_PER_TEXT];

    // Pass 1: register every term and count document frequencies.
    for (int i = 0; i < termCount; i++) termDocFreq[i] = 0;
    for (int i = 0; i < entryCount; i++)
    {
        KnowledgeEntry* e = &entries[i];
        int qn = collectTerms(e->question, terms, MAX_TERMS_PER_TEXT, true, false);
        int an = collectTerms(e->answer, terms + qn, MAX_TERMS_PER_TEXT - qn, true, false);
        // Count each term once per entry.
        for (int a = 0; a < qn + an; a++)
        {
            bool seen = false;
            for (int b = 0; b < a; b++) if (terms[b].id == terms[a].id) { seen = true; break; }
            if (!seen) termDocFreq[terms[a].id]++;
        }
    }

    // Pass 2: weighted vectors.
    for (int i = 0; i < entryCount; i++)
        indexEntry(&entries[i]);
}

int addKnowledgeEntry(const char* question, const char* answer, int domain, KnowledgeSource source)
{
    char* q = trimmedCopy(question, question + strlen(question));
    char* a = trimmedCopy(answer, answer + strlen(answer));
    if (!q || !a || !appendEntry(q, a, domain, source))
    {
        free(q);
        free(a);
        return -1;
    }

    int id = entryCount - 1;
    KnowledgeEntry* e = &entries[id];

    if (source == KNOWLEDGE_LEARNED)
    {
        for (int i = 0; i < id; i++)
        {
            if (entries[i].source == KNOWLEDGE_LEARNED && !entries[i].disabled &&
                strcmp(entries[i].normalizedQuestion, e->normalizedQuestion) == 0)
                entries[i].disabled = true;
        }
    }

    // Incremental: count this entry's terms, then weigh it with the
    // current statistics. Older entries keep slightly stale IDF weights
    // until the next rebuild, which is harmless for ranking.
    static TermWeight terms[MAX_TERMS_PER_TEXT];
    int qn = collectTerms(e->question, terms, MAX_TERMS_PER_TEXT, true, false);
    int an = collectTerms(e->answer, terms + qn, MAX_TERMS_PER_TEXT - qn, true, false);
    for (int a2 = 0; a2 < qn + an; a2++)
    {
        bool seen = false;
        for (int b = 0; b < a2; b++) if (terms[b].id == terms[a2].id) { seen = true; break; }
        if (!seen) termDocFreq[terms[a2].id]++;
    }
    indexEntry(e);
    return id;
}

static float sparseDot(const int* ids, const float* w, int n, const TermWeight* q, int qn)
{
    // Both sorted by id.
    float sum = 0.0f;
    int i = 0, j = 0;
    while (i < n && j < qn)
    {
        if (ids[i] == q[j].id) { sum += w[i] * q[j].weight; i++; j++; }
        else if (ids[i] < q[j].id) i++;
        else j++;
    }
    return sum;
}

// Sum of squared (unit-normalized) weights of the entry terms the query
// contains: 1.0 when the query has all of them.
static float sparseCoverage(const int* ids, const float* w, int n, const TermWeight* q, int qn)
{
    float sum = 0.0f;
    int i = 0, j = 0;
    while (i < n && j < qn)
    {
        if (ids[i] == q[j].id)
        {
            // A typo-corrected query term only partly counts.
            float credit = q[j].credit;
            sum += w[i] * w[i] * credit;
            i++; j++;
        }
        else if (ids[i] < q[j].id) i++;
        else j++;
    }
    return sum;
}

static bool sortedContains(const int* ids, int n, int id)
{
    int lo = 0, hi = n - 1;
    while (lo <= hi)
    {
        int mid = (lo + hi) / 2;
        if (ids[mid] == id) return true;
        if (ids[mid] < id) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

// Share of the query's (squared, unit-normalized) weight that appears
// anywhere in the entry: 1.0 when every query term is in its question or
// answer. Unknown query words never appear, so they pull this down.
static float queryCoverage(const KnowledgeEntry* e, const TermWeight* q, int qn)
{
    float sum = 0.0f;
    for (int j = 0; j < qn; j++)
    {
        if (q[j].id < 0) continue;
        if (sortedContains(e->questionTerms, e->questionTermCount, q[j].id) ||
            sortedContains(e->answerTerms, e->answerTermCount, q[j].id))
            sum += q[j].weight * q[j].weight * q[j].credit;
    }
    return sum;
}

int searchKnowledge(const char* query, int domainFilter, KnowledgeHit* outHits, int maxHits)
{
    static TermWeight terms[MAX_TERMS_PER_TEXT];
    if (maxHits <= 0 || entryCount == 0) return 0;

    int qn = collectTerms(query, terms, MAX_TERMS_PER_TEXT, false, true);
    weighTerms(terms, qn);
    qsort(terms, (size_t)qn, sizeof(TermWeight), compareTermId);
#ifdef KNOWLEDGE_DEBUG
    for (int j = 0; j < qn; j++)
        printf("   term %d '%s' w=%.2f credit=%.2f\n", terms[j].id, terms[j].id >= 0 ? termText[terms[j].id] : "?",
               terms[j].weight, terms[j].credit);
#endif

    char norm[512];
    normalizeKnowledgeText(query, norm, sizeof(norm));

    int found = 0;
    for (int i = 0; i < entryCount; i++)
    {
        KnowledgeEntry* e = &entries[i];
        if (e->disabled) continue;
        if (domainFilter != KNOWLEDGE_ANY_DOMAIN && e->domain != domainFilter && e->domain != KNOWLEDGE_DOMAIN_GENERAL)
            continue;

        float score;
        float qcov;
        if (norm[0] && e->normalizedQuestion && strcmp(norm, e->normalizedQuestion) == 0)
        {
            score = 1.0f;
            qcov = 1.0f;
        }
        else
        {
            if (qn == 0) continue;
            float qs = sparseDot(e->questionTerms, e->questionWeights, e->questionTermCount, terms, qn);
            if (qs <= 0.0f) continue; // must share something with the stored question itself

            // Coverage: how much of the stored question's weight appears in
            // the query. Cosine alone punishes a longer rephrasing ("Define
            // the median of a data set") against a short stored question
            // ("What is the median?"), even though every stored term is there.
            float coverage = sparseCoverage(e->questionTerms, e->questionWeights, e->questionTermCount, terms, qn);
            float as = sparseDot(e->answerTerms, e->answerWeights, e->answerTermCount, terms, qn);
            // Query coverage: how much of what was asked the entry
            // addresses at all. Also reported to callers, which use it to
            // avoid offering an answer that shares one word with a longer
            // question.
            qcov = queryCoverage(e, terms, qn);
            score = KB_W_QUESTION * qs + KB_W_COVERAGE * coverage + KB_W_QUERY_COVERAGE * qcov + KB_W_ANSWER * as;
#ifdef KNOWLEDGE_DEBUG
            if (score > 0.25f)
                printf("   kb %.3f qs=%.2f cov=%.2f as=%.2f qcov=%.2f  %s\n", score, qs, coverage, as, qcov, e->question);
#endif
        }

        // Taught answers win ties against the shipped corpus.
        if (e->source == KNOWLEDGE_LEARNED) score *= 1.05f;
        if (score > 1.0f) score = 1.0f;

        // Insert into the sorted top list.
        int pos = found;
        if (found < maxHits) found++;
        else if (score < outHits[maxHits - 1].score ||
                 (score == outHits[maxHits - 1].score && e->source != KNOWLEDGE_LEARNED)) continue;
        else pos = maxHits - 1;

        // Ties (two exact matches, both capped at 1.0) go to the taught entry.
        bool learned = e->source == KNOWLEDGE_LEARNED;
        while (pos > 0 && (outHits[pos - 1].score < score ||
                           (outHits[pos - 1].score == score && learned &&
                            entries[outHits[pos - 1].entry].source != KNOWLEDGE_LEARNED)))
        {
            if (pos < maxHits) outHits[pos] = outHits[pos - 1];
            pos--;
        }
        outHits[pos].entry = i;
        outHits[pos].score = score;
        outHits[pos].queryCoverage = qcov;
    }
    return found;
}

int countContentWords(const char* text)
{
    static Word words[MAX_TERMS_PER_TEXT];
    int n = splitWords(text, words, MAX_TERMS_PER_TEXT, true);
    int count = 0;
    for (int i = 0; i < n; i++)
        if (!words[i].stop) count++;
    return count;
}

bool knowledgeHitIsStrong(const KnowledgeHit* hit)
{
    if (hit->score >= KNOWLEDGE_EXACT_MATCH) return true;
    return hit->score >= KNOWLEDGE_STRONG_MATCH && hit->queryCoverage >= KNOWLEDGE_STRONG_MIN_COVERAGE;
}

bool knowledgeHitIsUsable(const KnowledgeHit* hit)
{
    if (knowledgeHitIsStrong(hit)) return true;
    return hit->score >= KNOWLEDGE_WEAK_MATCH && hit->queryCoverage >= KNOWLEDGE_WEAK_MIN_COVERAGE;
}

const KnowledgeEntry* getKnowledgeEntry(int id)
{
    if (id < 0 || id >= entryCount) return NULL;
    return &entries[id];
}

KnowledgeEntry* getKnowledgeEntryMutable(int id)
{
    if (id < 0 || id >= entryCount) return NULL;
    return &entries[id];
}

int getKnowledgeCount(void)
{
    return entryCount;
}

void disableKnowledgeEntry(int id)
{
    if (id >= 0 && id < entryCount) entries[id].disabled = true;
}

void clearKnowledgeTokenCaches(void)
{
    for (int i = 0; i < entryCount; i++)
    {
        for (int k = 0; k < KNOWLEDGE_MAX_TOKENIZERS; k++)
        {
            free(entries[i].answerTokens[k]);
            entries[i].answerTokens[k] = NULL;
            entries[i].answerTokenCount[k] = 0;
        }
    }
}

bool isKnownWord(const char* word, int length)
{
    char lower[64];
    if (length <= 0 || length >= (int)sizeof(lower)) return false;
    for (int i = 0; i < length; i++) lower[i] = (char)tolower((unsigned char)word[i]);
    return mapGet(&lexicon, lower, length) >= 0;
}
