#pragma once

// Core includes
#include <stdbool.h>

// Sayla's knowledge base: every question/answer pair from the training
// corpora, plus everything the user has taught it (learned.txt), indexed
// for search. It is the "retrieval" half of retrieval-augmented
// generation: engine.c looks up the entries closest to the user's message
// and uses them to ground what the neural network generates (see
// engine.c's grounded decoding), to decide which domain a question belongs
// to, and as a stored answer to fall back on when a generated draft doesn't
// read well.
//
// Search is TF-IDF with cosine similarity -- no neural embeddings -- over
// normalized words and word pairs, with typo tolerance for words the index
// has never seen. Scores run from 0 (nothing in common) to 1 (same
// question).
//
// Not thread-safe: only use it from one thread at a time (engine.c uses it
// from the init thread during startup and the main thread afterwards).

#define KNOWLEDGE_DOMAIN_GENERAL -1  // base corpus: greetings, about Sayla, study help
#define KNOWLEDGE_MAX_TOKENIZERS 8   // per-entry token caches (engine uses one per domain)

// Retrieval thresholds. A hit has a score (0..1) and a query coverage (the
// share of the question's words the entry addresses, 0..1); both must be
// high enough. Calibrated on tools/retrieval_dev.txt plus off-topic
// questions (see docs/DATA.md).
#define KNOWLEDGE_STRONG_MATCH        0.62f // confidently the same question...
#define KNOWLEDGE_STRONG_MIN_COVERAGE 0.50f // ...and not just one shared word
#define KNOWLEDGE_WEAK_MATCH          0.40f // related enough to ground an answer on...
#define KNOWLEDGE_WEAK_MIN_COVERAGE   0.50f // ...if it covers most of what was asked
#define KNOWLEDGE_EXACT_MATCH         0.97f // the same question, reworded at most trivially

typedef enum
{
    KNOWLEDGE_CORPUS,  // from a corpus file shipped with Sayla
    KNOWLEDGE_LEARNED  // taught by the user (learned.txt)
} KnowledgeSource;

typedef struct
{
    char* question;
    char* answer;
    int domain;              // a Domain value from engine.h, or KNOWLEDGE_DOMAIN_GENERAL
    KnowledgeSource source;
    bool disabled;           // replaced by a newer learned answer, or retired by feedback

    // Search index (built by rebuildKnowledgeIndex()).
    int* questionTerms;
    float* questionWeights;
    int questionTermCount;
    int* answerTerms;
    float* answerWeights;
    int answerTermCount;
    char* normalizedQuestion; // for exact-match checks

    // Token sequences of the answer, cached per tokenizer slot by the engine.
    int* answerTokens[KNOWLEDGE_MAX_TOKENIZERS];
    int answerTokenCount[KNOWLEDGE_MAX_TOKENIZERS];
} KnowledgeEntry;

typedef struct
{
    int entry;
    float score;          // overall match, 0..1
    float queryCoverage;  // share of the query's terms found in the entry, 0..1
} KnowledgeHit;

void initKnowledgeBase(void);
void freeKnowledgeBase(void);

// Parses "User: ...\nAssistant: ...\n\n" blocks (\r\n tolerated; an answer
// may span several lines, but not a blank line) and adds each pair.
// Returns the number of pairs added. Call rebuildKnowledgeIndex() after.
int addKnowledgeFromCorpusText(const char* text, int domain, KnowledgeSource source);

// Adds one pair. A learned entry disables older entries with the same
// normalized question (the newest teaching wins). Returns the entry id.
// Updates the index incrementally, so no rebuild is needed.
int addKnowledgeEntry(const char* question, const char* answer, int domain, KnowledgeSource source);

// Adds every word of `text` to the lexicon used by isKnownWord() without
// creating entries (used for the non-Q&A coding corpus).
void addKnowledgeLexiconText(const char* text);

void rebuildKnowledgeIndex(void);

// Best matches for `query`, highest score first. domainFilter restricts to
// one domain plus general entries; pass KNOWLEDGE_ANY_DOMAIN for all.
#define KNOWLEDGE_ANY_DOMAIN -100
int searchKnowledge(const char* query, int domainFilter, KnowledgeHit* outHits, int maxHits);

// Words in text that aren't stopwords ("explain more" has none; "what
// about sunsets" has one).
int countContentWords(const char* text);

// Threshold checks for a hit (see the constants above).
bool knowledgeHitIsStrong(const KnowledgeHit* hit);
bool knowledgeHitIsUsable(const KnowledgeHit* hit); // strong, or weak with enough coverage

const KnowledgeEntry* getKnowledgeEntry(int id);
KnowledgeEntry* getKnowledgeEntryMutable(int id);
int getKnowledgeCount(void);
void disableKnowledgeEntry(int id);

// Frees every entry's cached answer tokens (after a tokenizer changes).
void clearKnowledgeTokenCaches(void);

// True if the word (case-insensitive) appears anywhere in the corpora or
// learned text. Used to judge whether a generated reply is made of real words.
bool isKnownWord(const char* word, int length);

// Lowercases, strips punctuation, and collapses spaces -- the form used for
// exact question matching and feedback bookkeeping. Returns out.
char* normalizeKnowledgeText(const char* text, char* out, int outSize);
