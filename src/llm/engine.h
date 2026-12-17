#pragma once

// Core includes
#include <stdbool.h>

#define CORPUS_BASE_PATH       "corpus_base.txt"
#define CORPUS_MATH_PATH       "corpus_math.txt"
#define CORPUS_PHYSICS_PATH    "corpus_physics.txt"
#define CORPUS_CODING_PATH     "corpus_coding.txt"    // C source code (not Q&A)
#define CORPUS_CODING_QA_PATH  "corpus_coding_qa.txt" // coding questions and answers

#define MODEL_CACHE_MATH_PATH    "model_cache_math.bin"
#define MODEL_CACHE_PHYSICS_PATH "model_cache_physics.bin"
#define MODEL_CACHE_CODING_PATH  "model_cache_coding.bin"

// Bump when the model's math changes (layers, activations, residuals...),
// so caches trained under the old design are retrained instead of loaded.
// 2 = tanh hidden layer, residual connection around attention, trained on
// every position with Adam.
#define MODEL_ARCH_VERSION 2

#define LOSS_REPORT_INTERVAL 200   // print average loss every N optimizer steps, per domain
#define MAX_GENERATED_TOKENS 160   // hard cap per generated reply
#define PAD_TOKEN_ID   32          // ASCII space

typedef struct
{
    const char* name;      // display name, e.g. "Oriole 2"
    const char* cacheTag;  // "" for the unnamespaced path, otherwise a short filesystem-safe tag
    int contextLen;        // tokens the model sees at once
    int embeddingDim;      // token/position vector size; also the attention head size (residual connection)
    int hiddenSize;        // tanh hidden layer
    int vocabSize;         // BPE vocabulary target
    int trainEpochs;
    double learningRate;   // Adam peak learning rate (cosine-decayed)
    double sourceCodeFraction; // share of corpus_coding.txt windows used per epoch (it's large and not Q&A)
    const char* description;   // one line, shown when hovering the model in the picker
} ModelConfig;

typedef enum
{
    DOMAIN_MATH,
    DOMAIN_PHYSICS,
    DOMAIN_CODING,
    NUM_DOMAINS
} Domain;

typedef enum
{
    EFFORT_LOW,
    EFFORT_STANDARD,
    EFFORT_HIGH
} EffortLevel;

// Where a reply came from -- shown under each reply in the chat.
typedef enum
{
    REPLY_NONE,        // not an assistant reply (user message, or old history)
    REPLY_GENERATED,   // written by the neural network without a close knowledge match
    REPLY_GROUNDED,    // written by the network, steered by a knowledge base answer
    REPLY_RECALLED,    // a stored answer from the knowledge base, used as-is
    REPLY_RELATED,     // closest stored answer to a related question, clearly hedged
    REPLY_LEARNED,     // an answer the user taught (learned.txt)
    REPLY_CALCULATED,  // the calculator tool
    REPLY_ACKNOWLEDGED,// "Got it, I'll remember that" after a correction
    REPLY_UNKNOWN,     // an honest "I don't know that yet"
    REPLY_CANNED       // fixed greeting/fallback text
} ReplySource;

typedef struct
{
    ReplySource source;
    int domain;          // Domain, or -1 for general
    int knowledgeId;     // knowledge base entry used (-1 if none)
    float matchScore;    // retrieval score of that entry (0..1)
    float quality;       // quality score of the generated draft (0..1), or -1
    bool followUp;       // answered a follow-up ("explain more") using an earlier question
} ReplyInfo;

typedef struct
{
    bool isTraining;        // true while some domain is actively training (not just loading from cache)
    bool isDone;            // true once every domain's model is ready
    bool knowledgeReady;    // true once the knowledge base can answer (well before training ends)
    char domainName[48];    // e.g. "math, physics, coding" or "fine-tuning physics"
    long step;
    long totalSteps;
    double lastLoss;
    double secondsRemaining; // estimate, or -1 if unknown
} TrainingProgress;

// 1. name  2. cacheTag  3. contextLen  4. embeddingDim  5. hiddenSize
// 6. vocabSize  7. trainEpochs  8. learningRate  9. sourceCodeFraction
// 10. description
static const ModelConfig MODEL_REGISTRY[] =
{
    { "Oriole 1", "o1", 32, 128, 512, 1000, 30, 0.002, 0.25, "Small, trains in about an hour" },
    { "Oriole 2", "o2", 64, 160, 768, 1000, 60, 0.0015, 0.35, "Larger context, trains for several hours" },
};
#define NUM_REGISTERED_MODELS (int)(sizeof(MODEL_REGISTRY) / sizeof(MODEL_REGISTRY[0]))
#define DEFAULT_MODEL_INDEX (NUM_REGISTERED_MODELS - 1) // the newest model

int getModelCount(void);
const ModelConfig* getModelConfigAt(int index);
int getActiveModelIndex(void);

// Switches models without blocking: stops any training in progress, then
// loads (or trains, in the background) the selected model. The knowledge
// base keeps answering meanwhile.
void setActiveModelIndex(int index);

void setEffortLevel(EffortLevel level);
EffortLevel getEffortLevel(void);
const char* effortLevelDisplayName(EffortLevel level);

// Loads the knowledge base and learned data right away (fast), then loads
// or trains the domain models on a background thread.
void startEngineInitAsync(void);
TrainingProgress getTrainingProgress(void);

// Synchronous version of startEngineInitAsync() (used by tools).
void initEngine(void);

// Call once per frame from the main thread: installs finished fine-tuning
// results and starts new fine-tuning when taught examples are waiting.
void updateEngine(void);

// Answers userText. Never blocks on training: before the models are ready,
// replies come from the knowledge base and tools only.
void generateResponse(const char* userText, char* outputBuffer, int maxLen);
ReplyInfo getLastReplyInfo(void);
const char* replySourceLabel(ReplySource source);

// Token count for an attachment chip, or -1 if no tokenizer is ready yet.
int countTokens(const char* text);

void freeEngine(void);
Domain getLastResponseDomain(void);
bool getLastResponseHadDomainMatch(void);
const char* domainDisplayName(Domain d);

// Training statistics for the active model's domain d (for the UI).
bool getDomainTrainingSummary(Domain d, int* epochs, double* trainLoss, int* learnedFolded);

// ---- Hooks used by learning.c ----
// Queues a fine-tuning pass for the domain (or all domains for d < 0).
void requestFineTune(int domain);

// True while taught examples are waiting to be trained in, or being trained in.
bool hasPendingLearning(void);