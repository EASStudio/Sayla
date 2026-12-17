// Module includes
#include "engine.h"
#include "BPE.h"
#include "network.h"
#include "embedding.h"
#include "attention.h"
#include "cache.h"
#include "conversation_memory.h"
#include "knowledge.h"
#include "learning.h"
#include "calc.h"
#include "reply_quality.h"
#include "optimizer.h"
#include "rng.h"
#include "chat_history.h"

// Core includes
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <ctype.h>
#include <float.h>

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  #include <process.h>

  #define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
  #define pthread_mutex_t SRWLOCK
  #define pthread_mutex_lock(mtx) AcquireSRWLockExclusive(mtx)
  #define pthread_mutex_unlock(mtx) ReleaseSRWLockExclusive(mtx)

  #define pthread_t HANDLE

  static unsigned __stdcall saylaThreadTrampoline(void* arg);
  typedef struct { void* (*fn)(void*); void* arg; } SaylaThreadStart;

  static int saylaThreadCreate(HANDLE* thread, void* (*fn)(void*), void* arg)
  {
      SaylaThreadStart* start = (SaylaThreadStart*)malloc(sizeof(SaylaThreadStart));
      if (!start) return 1;
      start->fn = fn;
      start->arg = arg;
      *thread = (HANDLE)_beginthreadex(NULL, 0, saylaThreadTrampoline, start, 0, NULL);
      if (*thread == 0) { free(start); return 1; }
      return 0;
  }

  static unsigned __stdcall saylaThreadTrampoline(void* arg)
  {
      SaylaThreadStart start = *(SaylaThreadStart*)arg;
      free(arg);
      start.fn(start.arg);
      return 0;
  }

  #define pthread_create(thread, attr, start_routine, arg) saylaThreadCreate((thread), (start_routine), (arg))
  #define pthread_join(thread, retval) \
    ((WaitForSingleObject((thread), INFINITE) == WAIT_OBJECT_0) ? (CloseHandle(thread), 0) : -1)

  static double monotonicSeconds(void) { return (double)GetTickCount64() / 1000.0; }
#else
  #include <pthread.h>
  static double monotonicSeconds(void)
  {
      struct timespec ts;
      clock_gettime(CLOCK_MONOTONIC, &ts);
      return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
  }
#endif

// ============================================================================
// Overview
//
// Three independent domain models (math, physics, coding). Each is:
//   token + positional embeddings -> single-head causal self-attention
//   -> residual add (attention output + the position's own embedding)
//   -> tanh hidden layer -> softmax over the vocabulary.
// Every position in a training window predicts its next token, and all
// weights are updated with Adam (see optimizer.h). Domains train in
// parallel, one thread each.
//
// Answers combine the model with a knowledge base (knowledge.h):
//   1. corrections ("Actually, ...") are learned, not answered (learning.h)
//   2. calculator tool for plain arithmetic (calc.h)
//   3. retrieve the closest stored Q&A pairs
//   4. generate several drafts, steered toward the retrieved answers
//      ("grounded decoding", see generateDraft)
//   5. score the drafts (reply_quality.h) and use the best one, or fall
//      back to the stored answer, or say honestly that it doesn't know.
// ============================================================================

// Fallback seed text, used per file only if that corpus file doesn't exist,
// so the app still runs. Replace the corpus files with real content.
static const char* BASE_SEED_CORPUS =
    "User: Hi\nAssistant: Hi! Ask me about math, physics, or coding.\n\n"
    "User: Who are you?\nAssistant: I'm Sayla, a small language model written in C.\n\n";

static const char* MATH_SEED_CORPUS =
    "User: What is two plus two?\nAssistant: Two plus two equals four.\n\n"
    "User: What is the derivative of x squared?\nAssistant: The derivative of x squared is 2x.\n\n";

static const char* PHYSICS_SEED_CORPUS =
    "User: What is Newton's second law?\nAssistant: Force equals mass times acceleration, F = ma.\n\n"
    "User: What is velocity?\nAssistant: Velocity is the rate of change of position, with direction.\n\n";

static const char* CODING_SEED_CORPUS =
    "User: What is a function?\nAssistant: A function is a named block of code that takes inputs and returns a result.\n\n"
    "User: What is a loop?\nAssistant: A loop repeats a block of code while a condition is true.\n\n";

static const char* domainNames[NUM_DOMAINS]      = { "math", "physics", "coding" };
static const char* domainCorpusPaths[NUM_DOMAINS] = { CORPUS_MATH_PATH, CORPUS_PHYSICS_PATH, CORPUS_CODING_QA_PATH };
static const char* domainCachePaths[NUM_DOMAINS]  = { MODEL_CACHE_MATH_PATH, MODEL_CACHE_PHYSICS_PATH, MODEL_CACHE_CODING_PATH };

// ---- Model registry ------------------------------------------------------------

static int activeModelIndex = DEFAULT_MODEL_INDEX;

int getModelCount(void) { return NUM_REGISTERED_MODELS; }

const ModelConfig* getModelConfigAt(int index)
{
    if (index < 0 || index >= NUM_REGISTERED_MODELS) index = 0;
    return &MODEL_REGISTRY[index];
}

int getActiveModelIndex(void) { return activeModelIndex; }

static const ModelConfig* activeModel(void) { return &MODEL_REGISTRY[activeModelIndex]; }

// model_cache_<domain>.bin for an empty tag, else model_cache_<domain>_<tag>.bin.
static void buildCachePath(char* out, size_t outSize, Domain d, const ModelConfig* model)
{
    if (model->cacheTag[0] == '\0')
        snprintf(out, outSize, "%s", domainCachePaths[d]);
    else
        snprintf(out, outSize, "model_cache_%s_%s.bin", domainNames[d], model->cacheTag);
}

static CacheShape shapeFor(const ModelConfig* model)
{
    CacheShape shape;
    shape.archVersion = MODEL_ARCH_VERSION;
    shape.contextLen = model->contextLen;
    shape.embeddingDim = model->embeddingDim;
    shape.headDim = model->embeddingDim;
    shape.hiddenSize = model->hiddenSize;
    return shape;
}

static const char* domainSeed(Domain d)
{
    switch (d)
    {
        case DOMAIN_MATH:    return MATH_SEED_CORPUS;
        case DOMAIN_PHYSICS: return PHYSICS_SEED_CORPUS;
        case DOMAIN_CODING:  return CODING_SEED_CORPUS;
        default:             return "";
    }
}

// Reads `path` into a malloc'd, null-terminated buffer with \r removed.
// Returns a copy of `seed` if the file is missing or empty, or NULL if seed
// is NULL too.
static char* loadFileOrSeed(const char* path, const char* seed)
{
    FILE* f = fopen(path, "rb");
    char* buf = NULL;
    size_t n = 0;

    if (f)
    {
        fseek(f, 0, SEEK_END);
        long size = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (size > 0)
        {
            buf = (char*)malloc((size_t)size + 1);
            if (buf) n = fread(buf, 1, (size_t)size, f);
        }
        fclose(f);
    }

    if (buf == NULL || n == 0)
    {
        free(buf);
        if (seed == NULL) return NULL;
        n = strlen(seed);
        buf = (char*)malloc(n + 1);
        if (!buf) return NULL;
        memcpy(buf, seed, n);
    }

    // Line endings shouldn't change what the model learns (or invalidate a
    // cache when a file is checked out with different settings).
    size_t o = 0;
    for (size_t i = 0; i < n; i++)
        if (buf[i] != '\r' && buf[i] != '\0') buf[o++] = buf[i];
    buf[o] = '\0';
    return buf;
}

static char* concatTexts(const char* a, const char* b)
{
    size_t la = a ? strlen(a) : 0, lb = b ? strlen(b) : 0;
    char* out = (char*)malloc(la + lb + 2);
    if (!out) return NULL;
    if (la) memcpy(out, a, la);
    size_t o = la;
    if (la && lb && a[la - 1] != '\n') out[o++] = '\n';
    if (lb) memcpy(out + o, b, lb);
    out[o + lb] = '\0';
    return out;
}

// ---- Per-domain state --------------------------------------------------------

typedef struct
{
    Tokenizer tokenizer;
    EmbeddingTable tokens;
    EmbeddingTable positions;
    AttentionLayer attention;
    Network network;
    CacheTrainingInfo info;
    bool allocated;           // tensors exist (tokenizer included)
} DomainModel;

typedef struct
{
    char* qaText;             // base corpus + this domain's Q&A
    char* sourceText;         // corpus_coding.txt for coding, else NULL
    char* cacheKey;           // exact text the cached model was trained on
    int* qaTokens;
    int qaTokenCount;
    int* sourceTokens;
    int sourceTokenCount;
} DomainCorpus;

static DomainModel models[NUM_DOMAINS];
static DomainCorpus corpora[NUM_DOMAINS];

// Shared state between the training threads and the main thread.
static pthread_mutex_t stateMutex = PTHREAD_MUTEX_INITIALIZER;
static bool domainReady[NUM_DOMAINS];
static bool cancelRequested = false;
static bool knowledgeLoaded = false;

typedef struct
{
    bool active;              // training (not just loading) right now
    bool finished;
    char phase[24];           // "training", "fine-tuning", "loading"
    long step;
    long totalSteps;
    double loss;
    double startTime;
    long startStep;
} DomainProgress;

static DomainProgress domainProgress[NUM_DOMAINS];

static pthread_t initThread;
static bool initThreadRunning = false;   // main thread only

static bool isCancelRequested(void)
{
    pthread_mutex_lock(&stateMutex);
    bool c = cancelRequested;
    pthread_mutex_unlock(&stateMutex);
    return c;
}

static bool isDomainReady(Domain d)
{
    pthread_mutex_lock(&stateMutex);
    bool r = domainReady[d];
    pthread_mutex_unlock(&stateMutex);
    return r;
}

static void setDomainReady(Domain d, bool ready)
{
    pthread_mutex_lock(&stateMutex);
    domainReady[d] = ready;
    pthread_mutex_unlock(&stateMutex);
}

static void setProgress(Domain d, bool active, const char* phase, long step, long total, double loss)
{
    pthread_mutex_lock(&stateMutex);
    DomainProgress* p = &domainProgress[d];
    if (active && (!p->active || strcmp(p->phase, phase) != 0))
    {
        p->startTime = monotonicSeconds();
        p->startStep = step;
    }
    p->active = active;
    snprintf(p->phase, sizeof(p->phase), "%s", phase);
    p->step = step;
    p->totalSteps = total;
    p->loss = loss;
    pthread_mutex_unlock(&stateMutex);
}

static void setProgressFinished(Domain d)
{
    pthread_mutex_lock(&stateMutex);
    domainProgress[d].active = false;
    domainProgress[d].finished = true;
    pthread_mutex_unlock(&stateMutex);
}

TrainingProgress getTrainingProgress(void)
{
    TrainingProgress out;
    memset(&out, 0, sizeof(out));
    out.secondsRemaining = -1.0;

    pthread_mutex_lock(&stateMutex);
    out.knowledgeReady = knowledgeLoaded;
    out.isDone = true;
    int activeCount = 0;
    double lossSum = 0.0;
    double remaining = 0.0;
    bool remainingKnown = true;
    size_t o = 0;

    for (int d = 0; d < NUM_DOMAINS; d++)
    {
        const DomainProgress* p = &domainProgress[d];
        if (!domainReady[d]) out.isDone = false;
        if (!p->active) continue;

        activeCount++;
        out.isTraining = true;
        out.step += p->step;
        out.totalSteps += p->totalSteps;
        lossSum += p->loss;

        double elapsed = monotonicSeconds() - p->startTime;
        long done = p->step - p->startStep;
        if (done > 20 && elapsed > 2.0)
        {
            double perStep = elapsed / (double)done;
            double left = perStep * (double)(p->totalSteps - p->step);
            if (left > remaining) remaining = left; // domains run in parallel
        }
        else remainingKnown = false;

        int pct = p->totalSteps > 0 ? (int)(100.0 * (double)p->step / (double)p->totalSteps) : 0;
        if (pct > 100) pct = 100;
        bool plainTraining = strcmp(p->phase, "training") == 0;
        int n = plainTraining
            ? snprintf(out.domainName + o, sizeof(out.domainName) - o, "%s%s %d%%", o ? ", " : "", domainNames[d], pct)
            : snprintf(out.domainName + o, sizeof(out.domainName) - o, "%s%s %s %d%%", o ? ", " : "", p->phase, domainNames[d], pct);
        if (n > 0 && (size_t)n < sizeof(out.domainName) - o) o += (size_t)n;
    }

    if (activeCount > 0)
    {
        out.lastLoss = lossSum / activeCount;
        if (remainingKnown) out.secondsRemaining = remaining;
    }
    else if (!out.isDone)
    {
        snprintf(out.domainName, sizeof(out.domainName), "models");
    }
    pthread_mutex_unlock(&stateMutex);
    return out;
}

bool getDomainTrainingSummary(Domain d, int* epochs, double* trainLoss, int* learnedFolded)
{
    if (d < 0 || d >= NUM_DOMAINS || !isDomainReady(d)) return false;
    if (epochs) *epochs = models[d].info.epochsCompleted;
    if (trainLoss) *trainLoss = models[d].info.trainLoss;
    if (learnedFolded) *learnedFolded = models[d].info.learnedFolded;
    return true;
}

// ---- Model allocation ---------------------------------------------------------

static void freeDomainModelTensors(DomainModel* m, bool includeTokenizer)
{
    if (!m->allocated) return;
    freeNetwork(&m->network);
    freeEmbeddingTable(&m->tokens);
    freeEmbeddingTable(&m->positions);
    freeAttentionLayer(&m->attention);
    if (includeTokenizer)
    {
        freeTokenizer(&m->tokenizer);
        m->allocated = false;
    }
}

static void initDomainModelTensors(DomainModel* m, const ModelConfig* config, Rng* rng)
{
    int vocab = m->tokenizer.vocabSize;
    int dim = config->embeddingDim;

    initEmbeddingTableWithRng(&m->tokens, vocab, dim, 0.1, rng);
    initEmbeddingTableWithRng(&m->positions, config->contextLen, dim, 0.1, rng);
    initAttentionLayerScaled(&m->attention, config->contextLen, dim, dim, rng);

    int sizes[] = { dim, config->hiddenSize, vocab };
    initNetworkWithRng(&m->network, sizes, 2, config->learningRate, rng);

    memset(&m->info, 0, sizeof(m->info));
    m->info.heldOutLoss = -1.0;
    m->allocated = true;
}

// A copy of the weights for fine-tuning (the tokenizer is shared, not copied).
static bool copyDomainModel(DomainModel* dst, const DomainModel* src)
{
    memset(dst, 0, sizeof(*dst));
    bool ok = copyEmbeddingTable(&dst->tokens, &src->tokens) &&
              copyEmbeddingTable(&dst->positions, &src->positions) &&
              copyAttentionLayer(&dst->attention, &src->attention) &&
              copyNetwork(&dst->network, &src->network);
    dst->info = src->info;
    dst->allocated = true;
    if (!ok)
    {
        freeNetwork(&dst->network);
        freeEmbeddingTable(&dst->tokens);
        freeEmbeddingTable(&dst->positions);
        freeAttentionLayer(&dst->attention);
        dst->allocated = false;
    }
    return ok;
}

static bool allocTrainingState(DomainModel* m)
{
    return allocNetworkTrainingState(&m->network) &&
           allocAttentionTrainingState(&m->attention) &&
           allocEmbeddingTrainingState(&m->tokens) &&
           allocEmbeddingTrainingState(&m->positions);
}

static void freeTrainingState(DomainModel* m)
{
    freeNetworkTrainingState(&m->network);
    freeAttentionTrainingState(&m->attention);
    freeEmbeddingTrainingState(&m->tokens);
    freeEmbeddingTrainingState(&m->positions);
}

static int* encodeText(Tokenizer* t, const char* text, int* outCount)
{
    size_t len = text ? strlen(text) : 0;
    int* tokens = (int*)malloc(sizeof(int) * (len + 1));
    if (!tokens) { *outCount = 0; return NULL; }
    *outCount = (len > 0) ? tokenizeEncode(t, text, tokens) : 0;
    return tokens;
}

// ============================================================================
// Training
// ============================================================================

#define GRAD_CLIP_NORM 1.0
#define WARMUP_STEPS 200
#define FINAL_LR_FRACTION 0.1

typedef struct
{
    const int* tokens;
    int count;
    double fraction;   // share of this stream's windows used per epoch (0..1]
    int repeats;       // each chosen window is used this many times per epoch
} TokenStream;

typedef struct
{
    int stream;
    int start;
    int length;        // tokens in the window, including the final target
} TrainWindow;

// Scratch buffers for one training run.
typedef struct
{
    double* X;         // L x dim
    double* hidden;    // dim (network input for one position)
    double* inputGrad; // dim
    double* dOut;      // L x dim
    double* dXattn;    // L x dim
    double* dXres;     // L x dim
} TrainScratch;

static bool allocScratch(TrainScratch* s, int contextLen, int dim)
{
    size_t n = (size_t)contextLen * (size_t)dim;
    s->X = (double*)calloc(n, sizeof(double));
    s->hidden = (double*)calloc((size_t)dim, sizeof(double));
    s->inputGrad = (double*)calloc((size_t)dim, sizeof(double));
    s->dOut = (double*)calloc(n, sizeof(double));
    s->dXattn = (double*)calloc(n, sizeof(double));
    s->dXres = (double*)calloc(n, sizeof(double));
    return s->X && s->hidden && s->inputGrad && s->dOut && s->dXattn && s->dXres;
}

static void freeScratch(TrainScratch* s)
{
    free(s->X); free(s->hidden); free(s->inputGrad);
    free(s->dOut); free(s->dXattn); free(s->dXres);
    memset(s, 0, sizeof(*s));
}

// X[i] = token embedding + position embedding.
static void embedSequence(DomainModel* m, const int* tokens, int count, double* X)
{
    int dim = m->tokens.embeddingDim;
    for (int i = 0; i < count; i++)
    {
        const double* tv = getEmbedding(&m->tokens, tokens[i]);
        const double* pv = getEmbedding(&m->positions, i);
        double* x = &X[i * dim];
        for (int e = 0; e < dim; e++) x[e] = tv[e] + pv[e];
    }
}

// One window: positions 0..L-1 each predict the token after them.
// Accumulates gradients (averaged over positions) and returns the summed loss.
static double trainWindow(DomainModel* m, TrainScratch* s, const int* tokens, int windowLength, int* outPredictions)
{
    int L = windowLength - 1;
    int dim = m->tokens.embeddingDim;
    double weight = 1.0 / (double)L;
    double loss = 0.0;

    embedSequence(m, tokens, L, s->X);
    const double* out = attentionForward(&m->attention, s->X, L);

    for (int i = 0; i < L; i++)
    {
        const double* a = &out[i * dim];
        const double* x = &s->X[i * dim];
        for (int e = 0; e < dim; e++) s->hidden[e] = a[e] + x[e]; // residual connection

        loss += accumulateNetworkGradients(&m->network, s->hidden, tokens[i + 1], weight, s->inputGrad);

        // The residual sends the same gradient both into attention's output
        // and straight back to this position's embedding.
        memcpy(&s->dOut[i * dim], s->inputGrad, sizeof(double) * (size_t)dim);
        memcpy(&s->dXres[i * dim], s->inputGrad, sizeof(double) * (size_t)dim);
    }

    attentionBackward(&m->attention, s->X, s->dOut, L, s->dXattn);

    for (int i = 0; i < L; i++)
    {
        double* g = &s->dXattn[i * dim];
        const double* r = &s->dXres[i * dim];
        for (int e = 0; e < dim; e++) g[e] += r[e];
        accumulateEmbeddingGradient(&m->tokens, tokens[i], g);
        accumulateEmbeddingGradient(&m->positions, i, g);
    }

    *outPredictions = L;
    return loss;
}

static void optimizerStep(DomainModel* m, AdamState* adam, double learningRate)
{
    double norm2 = networkGradSquaredNorm(&m->network) +
                   attentionGradSquaredNorm(&m->attention) +
                   embeddingGradSquaredNorm(&m->tokens) +
                   embeddingGradSquaredNorm(&m->positions);

    beginAdamStep(adam, learningRate, sqrt(norm2), GRAD_CLIP_NORM);
    applyNetworkGradients(&m->network, adam);
    applyAttentionGradients(&m->attention, adam);
    applyEmbeddingGradients(&m->tokens, adam);
    applyEmbeddingGradients(&m->positions, adam);
}

// All windows of every stream (before sampling), stride = half a context.
static TrainWindow* listWindows(const TokenStream* streams, int streamCount, int contextLen, int offsetSeed, int* outCount)
{
    int stride = contextLen / 2;
    if (stride < 1) stride = 1;
    int windowLen = contextLen + 1;

    long capacity = 0;
    for (int s = 0; s < streamCount; s++)
    {
        if (streams[s].count < 2) continue;
        long perStream = streams[s].count / stride + 2;
        capacity += perStream * (streams[s].repeats > 0 ? streams[s].repeats : 1);
    }

    TrainWindow* list = (TrainWindow*)malloc(sizeof(TrainWindow) * (size_t)(capacity > 0 ? capacity : 1));
    int count = 0;
    if (!list) { *outCount = 0; return NULL; }

    for (int s = 0; s < streamCount; s++)
    {
        const TokenStream* st = &streams[s];
        if (st->count < 2) continue;

        if (st->count <= windowLen)
        {
            for (int r = 0; r < (st->repeats > 0 ? st->repeats : 1); r++)
            {
                list[count].stream = s;
                list[count].start = 0;
                list[count].length = st->count;
                count++;
            }
            continue;
        }

        // Shift the window grid a little each epoch so boundaries move.
        int offset = (offsetSeed * 7 + s * 13) % stride;
        for (int r = 0; r < (st->repeats > 0 ? st->repeats : 1); r++)
        {
            int rOffset = (offset + r * (stride / 3 + 1)) % stride;
            for (int start = rOffset; start + windowLen <= st->count && count < capacity; start += stride)
            {
                list[count].stream = s;
                list[count].start = start;
                list[count].length = windowLen;
                count++;
            }
        }
    }

    *outCount = count;
    return list;
}

// How many windows an epoch uses, after sampling (for step planning).
static long windowsPerEpoch(const TokenStream* streams, int streamCount, int contextLen)
{
    int count = 0;
    TrainWindow* all = listWindows(streams, streamCount, contextLen, 0, &count);
    long sampled = 0;
    for (int s = 0; s < streamCount; s++)
    {
        long n = 0;
        for (int i = 0; i < count; i++) if (all[i].stream == s) n++;
        double f = streams[s].fraction;
        if (f <= 0.0 || f > 1.0) f = 1.0;
        sampled += (long)ceil((double)n * f);
    }
    free(all);
    return sampled;
}

typedef struct
{
    Domain domain;
    DomainModel* model;
    const ModelConfig* config;
    TokenStream streams[4];
    int streamCount;
    int firstEpoch;          // epochs already completed before this run
    int lastEpoch;           // train until this many epochs are completed
    double peakLearningRate;
    long warmupSteps;
    double finalFraction;
    const char* phase;       // shown in progress ("training" / "fine-tuning")
    // Checkpointing (NULL cachePath = none).
    const char* cachePath;
    const char* cacheKey;
    bool checkpointEachEpoch;
    int learnedCount;
    uint32_t learnedHash;
    // Result.
    double finalLoss;
    bool completed;
} TrainJob;

static bool runTraining(TrainJob* job)
{
    DomainModel* m = job->model;
    const ModelConfig* config = job->config;
    Domain d = job->domain;
    Rng rng;
    rngSeed(&rng, 1234u + (uint64_t)d * 7919u + (uint64_t)job->firstEpoch * 104729u);

    job->completed = false;
    if (job->lastEpoch <= job->firstEpoch) { job->completed = true; return true; }

    TrainScratch scratch;
    if (!allocScratch(&scratch, config->contextLen, config->embeddingDim) || !allocTrainingState(m))
    {
        printf("engine: [%s] out of memory for training\n", domainNames[d]);
        freeScratch(&scratch);
        freeTrainingState(m);
        return false;
    }

    long perEpoch = windowsPerEpoch(job->streams, job->streamCount, config->contextLen);
    long totalSteps = perEpoch * (long)job->lastEpoch;
    long step = perEpoch * (long)job->firstEpoch;

    AdamState adam;
    initAdam(&adam, job->peakLearningRate);
    // Adam's moments start fresh on a resumed run; a short warmup keeps the
    // first steps gentle while they rebuild.
    long warmup = job->firstEpoch > 0 ? (job->warmupSteps / 2) : job->warmupSteps;
    long stepAtStart = step;

    setProgress(d, true, job->phase, step, totalSteps, 0.0);
    printf("engine: [%s] %s epochs %d..%d, %ld steps per epoch\n", domainNames[d], job->phase,
           job->firstEpoch + 1, job->lastEpoch, perEpoch);
    fflush(stdout);

    bool cancelled = false;
    double epochLoss = 0.0;

    for (int epoch = job->firstEpoch; epoch < job->lastEpoch && !cancelled; epoch++)
    {
        int windowCount = 0;
        TrainWindow* windows = listWindows(job->streams, job->streamCount, config->contextLen, epoch, &windowCount);
        if (!windows) break;

        // Sample each stream down to its fraction, then shuffle everything.
        int* order = (int*)malloc(sizeof(int) * (size_t)(windowCount > 0 ? windowCount : 1));
        int used = 0;
        for (int s = 0; s < job->streamCount; s++)
        {
            int first = used;
            for (int i = 0; i < windowCount; i++)
                if (windows[i].stream == s) order[used++] = i;
            int n = used - first;
            double f = job->streams[s].fraction;
            if (f > 0.0 && f < 1.0)
            {
                rngShuffle(&rng, order + first, n);
                used = first + (int)ceil((double)n * f);
            }
        }
        rngShuffle(&rng, order, used);

        double lossSum = 0.0;
        long predictions = 0;
        double reportLoss = 0.0;
        long reportPredictions = 0;

        for (int w = 0; w < used; w++)
        {
            const TrainWindow* win = &windows[order[w]];
            const int* toks = job->streams[win->stream].tokens + win->start;

            int n = 0;
            double loss = trainWindow(m, &scratch, toks, win->length, &n);
            lossSum += loss;
            predictions += n;
            reportLoss += loss;
            reportPredictions += n;

            // One cosine schedule across the whole run, even when resumed
            // from a checkpoint; a resumed run gets its own short warmup.
            double lr;
            long sinceStart = step - stepAtStart;
            if (stepAtStart == 0)
            {
                lr = scheduledLearningRate(step, totalSteps, warmup, job->peakLearningRate, job->finalFraction);
            }
            else
            {
                double globalLr = scheduledLearningRate(step, totalSteps, 0, job->peakLearningRate, job->finalFraction);
                double warm = (sinceStart < warmup) ? (double)(sinceStart + 1) / (double)warmup : 1.0;
                lr = globalLr * warm;
            }
            optimizerStep(m, &adam, lr);
            step++;

            if ((step & 7) == 0)
            {
                setProgress(d, true, job->phase, step, totalSteps,
                            reportPredictions ? reportLoss / reportPredictions : 0.0);
                if (isCancelRequested()) { cancelled = true; break; }
            }

            if (step % LOSS_REPORT_INTERVAL == 0 && reportPredictions > 0)
            {
                printf("training [%s]: step %ld/%ld (epoch %d/%d) | loss %.4f | lr %.5f\n",
                       domainNames[d], step, totalSteps, epoch + 1, job->lastEpoch,
                       reportLoss / reportPredictions, lr);
                fflush(stdout);
                reportLoss = 0.0;
                reportPredictions = 0;
            }
        }

        free(order);
        free(windows);
        if (cancelled) break;

        epochLoss = predictions ? lossSum / predictions : 0.0;
        m->info.epochsCompleted = epoch + 1;
        m->info.trainLoss = epochLoss;
        m->info.totalSteps = step;
        printf("engine: [%s] %s epoch %d/%d done, average loss %.4f\n",
               domainNames[d], job->phase, epoch + 1, job->lastEpoch, epochLoss);
        fflush(stdout);

        if (job->cachePath && (job->checkpointEachEpoch || epoch + 1 == job->lastEpoch))
        {
            CacheShape shape = shapeFor(config);
            m->info.learnedFolded = job->learnedCount;
            m->info.learnedHash = job->learnedHash;
            if (!saveModelCache(job->cachePath, job->cacheKey, &shape, &m->info,
                                &m->tokenizer, &m->tokens, &m->positions, &m->attention, &m->network))
                printf("engine: [%s] couldn't write %s\n", domainNames[d], job->cachePath);
        }
    }

    freeTrainingState(m);
    freeScratch(&scratch);
    job->finalLoss = epochLoss;
    job->completed = !cancelled;
    return !cancelled;
}

// ---- Learned-data folding (fine-tuning) ---------------------------------------

#define FINE_TUNE_LEARNING_RATE 0.0006
#define FINE_TUNE_TARGET_WINDOWS 1500 // learned windows per pass, before replay
#define FINE_TUNE_EPOCHS 3

// Trains `m` on the learned text plus a replay sample of its corpus.
static bool fineTuneModel(Domain d, DomainModel* m, const ModelConfig* config, const DomainCorpus* corpus,
                          const char* learnedText, int learnedCount, uint32_t learnedHash,
                          const char* cachePath)
{
    int learnedTokenCount = 0;
    int* learnedTokens = encodeText(&m->tokenizer, learnedText, &learnedTokenCount);
    if (!learnedTokens || learnedTokenCount < 2)
    {
        free(learnedTokens);
        return false;
    }

    TokenStream learnedOnly[1] = { { learnedTokens, learnedTokenCount, 1.0, 1 } };
    long baseWindows = windowsPerEpoch(learnedOnly, 1, config->contextLen);
    if (baseWindows < 1) baseWindows = 1;
    int repeats = (int)(FINE_TUNE_TARGET_WINDOWS / FINE_TUNE_EPOCHS / baseWindows);
    if (repeats < 2) repeats = 2;
    if (repeats > 40) repeats = 40;

    long learnedWindows = baseWindows * repeats;
    TokenStream qaOnly[1] = { { corpus->qaTokens, corpus->qaTokenCount, 1.0, 1 } };
    long qaWindows = windowsPerEpoch(qaOnly, 1, config->contextLen);
    double replayFraction = qaWindows > 0 ? (double)learnedWindows / (double)qaWindows : 0.0;
    if (replayFraction > 1.0) replayFraction = 1.0;

    TrainJob job;
    memset(&job, 0, sizeof(job));
    job.domain = d;
    job.model = m;
    job.config = config;
    job.streams[0] = (TokenStream){ learnedTokens, learnedTokenCount, 1.0, repeats };
    job.streams[1] = (TokenStream){ corpus->qaTokens, corpus->qaTokenCount, replayFraction, 1 };
    job.streamCount = 2;
    job.firstEpoch = 0;
    job.lastEpoch = FINE_TUNE_EPOCHS;
    job.peakLearningRate = FINE_TUNE_LEARNING_RATE;
    job.warmupSteps = 20;
    job.finalFraction = 0.2;
    job.phase = "fine-tuning";
    job.cachePath = NULL; // saved below with the full-run epoch count preserved

    int savedEpochs = m->info.epochsCompleted;
    double savedLoss = m->info.trainLoss;
    long savedSteps = m->info.totalSteps;

    printf("engine: [%s] fine-tuning on %d taught example(s) (%d tokens x %d, replay %.0f%%)\n",
           domainNames[d], learnedCount, learnedTokenCount, repeats, replayFraction * 100.0);
    bool ok = runTraining(&job);
    free(learnedTokens);

    // Fine-tuning doesn't change how far the main training got.
    m->info.epochsCompleted = savedEpochs;
    m->info.trainLoss = savedLoss;
    m->info.totalSteps = savedSteps;

    if (!ok) return false;

    m->info.learnedFolded = learnedCount;
    m->info.learnedHash = learnedHash;
    if (cachePath)
    {
        CacheShape shape = shapeFor(config);
        if (!saveModelCache(cachePath, corpus->cacheKey, &shape, &m->info,
                            &m->tokenizer, &m->tokens, &m->positions, &m->attention, &m->network))
            printf("engine: [%s] couldn't write %s after fine-tuning\n", domainNames[d], cachePath);
    }
    return true;
}

// ============================================================================
// Loading, training and folding each domain (background)
// ============================================================================

static void freeDomainCorpus(DomainCorpus* c)
{
    free(c->qaText);
    free(c->sourceText);
    free(c->cacheKey);
    free(c->qaTokens);
    free(c->sourceTokens);
    memset(c, 0, sizeof(*c));
}

// Reads the corpus files for every domain (main thread, before the
// knowledge base is built from them).
static void loadCorpora(void)
{
    char* base = loadFileOrSeed(CORPUS_BASE_PATH, BASE_SEED_CORPUS);

    for (int i = 0; i < NUM_DOMAINS; i++)
    {
        Domain d = (Domain)i;
        DomainCorpus* c = &corpora[d];
        freeDomainCorpus(c);

        char* domainText = loadFileOrSeed(domainCorpusPaths[d], domainSeed(d));
        c->qaText = concatTexts(base, domainText);
        free(domainText);

        if (d == DOMAIN_CODING)
            c->sourceText = loadFileOrSeed(CORPUS_CODING_PATH, NULL);

        c->cacheKey = concatTexts(c->qaText, c->sourceText);
    }

    free(base);
}

typedef struct
{
    Domain domain;
    int modelIndex;
    char* learnedText;       // snapshot taken on the main thread
    int learnedCount;
    uint32_t learnedHash;
} DomainJobInput;

// Loads a domain from its cache, or trains it (resuming from a checkpoint
// when there is one), then folds in taught examples. Runs on its own thread.
static void* domainWorker(void* arg)
{
    DomainJobInput* in = (DomainJobInput*)arg;
    Domain d = in->domain;
    const ModelConfig* config = getModelConfigAt(in->modelIndex);
    DomainModel* m = &models[d];
    DomainCorpus* c = &corpora[d];
    CacheShape shape = shapeFor(config);
    char cachePath[256];
    buildCachePath(cachePath, sizeof(cachePath), d, config);

    // Attention must be initialized before loading (its weights are
    // overwritten in place).
    Rng rng;
    rngSeed(&rng, 42u + (uint64_t)d * 31u + (uint64_t)in->modelIndex * 1009u);
    memset(m, 0, sizeof(*m));
    initAttentionLayerScaled(&m->attention, config->contextLen, config->embeddingDim, config->embeddingDim, &rng);

    CacheTrainingInfo info;
    bool loaded = loadModelCache(cachePath, c->cacheKey, &shape, &info,
                                 &m->tokenizer, &m->tokens, &m->positions, &m->attention, &m->network);
    if (loaded)
    {
        m->info = info;
        m->allocated = true;
        printf("engine: [%s] loaded %s (%d/%d epochs, loss %.3f, %d taught examples folded in)\n",
               domainNames[d], cachePath, info.epochsCompleted, config->trainEpochs, info.trainLoss, info.learnedFolded);
    }
    else
    {
        freeAttentionLayer(&m->attention);
        setProgress(d, true, "preparing", 0, 1, 0.0);
        printf("engine: [%s] no usable cache, building tokenizer and training from scratch...\n", domainNames[d]);
        fflush(stdout);

        // BPE training uses shared scratch space, so only one domain does it
        // at a time.
        static pthread_mutex_t bpeMutex = PTHREAD_MUTEX_INITIALIZER;
        pthread_mutex_lock(&bpeMutex);
        trainBPE(&m->tokenizer, c->cacheKey, config->vocabSize);
        pthread_mutex_unlock(&bpeMutex);

        initDomainModelTensors(m, config, &rng);
    }

    // Token streams (kept for fine-tuning replay later).
    free(c->qaTokens);
    free(c->sourceTokens);
    c->qaTokens = encodeText(&m->tokenizer, c->qaText, &c->qaTokenCount);
    c->sourceTokens = c->sourceText ? encodeText(&m->tokenizer, c->sourceText, &c->sourceTokenCount) : NULL;
    if (!c->sourceText) c->sourceTokenCount = 0;

    // SAYLA_TRAIN_EPOCHS=n trains (or resumes) only up to n epochs -- handy
    // for a quick test run. A later run without it continues from there.
    int targetEpochs = config->trainEpochs;
    const char* epochOverride = getenv("SAYLA_TRAIN_EPOCHS");
    if (epochOverride && atoi(epochOverride) > 0 && atoi(epochOverride) < targetEpochs)
        targetEpochs = atoi(epochOverride);

    bool ok = true;
    bool needsTraining = m->info.epochsCompleted < targetEpochs;

    if (needsTraining && !isCancelRequested())
    {
        int learnedTokenCount = 0;
        int* learnedTokens = (in->learnedCount > 0) ? encodeText(&m->tokenizer, in->learnedText, &learnedTokenCount) : NULL;

        TrainJob job;
        memset(&job, 0, sizeof(job));
        job.domain = d;
        job.model = m;
        job.config = config;
        job.streams[job.streamCount++] = (TokenStream){ c->qaTokens, c->qaTokenCount, 1.0, 1 };
        if (c->sourceTokenCount > 0)
            job.streams[job.streamCount++] = (TokenStream){ c->sourceTokens, c->sourceTokenCount, config->sourceCodeFraction, 1 };
        if (learnedTokenCount > 1)
            job.streams[job.streamCount++] = (TokenStream){ learnedTokens, learnedTokenCount, 1.0, 3 };
        job.firstEpoch = m->info.epochsCompleted;
        job.lastEpoch = targetEpochs;
        job.peakLearningRate = config->learningRate;
        job.warmupSteps = WARMUP_STEPS;
        job.finalFraction = FINAL_LR_FRACTION;
        job.phase = "training";
        job.cachePath = cachePath;
        job.cacheKey = c->cacheKey;
        job.checkpointEachEpoch = true;
        job.learnedCount = in->learnedCount;
        job.learnedHash = in->learnedHash;

        ok = runTraining(&job);
        free(learnedTokens);
    }

    // Fold in taught examples the weights haven't seen yet.
    if (ok && !isCancelRequested() && in->learnedCount > 0 && m->info.learnedHash != in->learnedHash)
    {
        ok = fineTuneModel(d, m, config, c, in->learnedText, in->learnedCount, in->learnedHash, cachePath);
    }

    setProgressFinished(d);
    if (ok && !isCancelRequested())
    {
        setDomainReady(d, true);
        printf("engine: [%s] ready\n", domainNames[d]);
    }
    else if (!ok)
    {
        printf("engine: [%s] %s\n", domainNames[d], isCancelRequested() ? "stopped" : "failed to train");
    }
    fflush(stdout);

    free(in->learnedText);
    free(in);
    return NULL;
}

typedef struct
{
    int modelIndex;
    DomainJobInput* inputs[NUM_DOMAINS];
} InitRun;

static void* initThreadFunc(void* arg)
{
    InitRun* run = (InitRun*)arg;
    pthread_t threads[NUM_DOMAINS];
    bool started[NUM_DOMAINS] = { false };

    for (int d = 0; d < NUM_DOMAINS; d++)
    {
        started[d] = pthread_create(&threads[d], NULL, domainWorker, run->inputs[d]) == 0;
        if (!started[d]) domainWorker(run->inputs[d]); // fall back to running it here
    }
    for (int d = 0; d < NUM_DOMAINS; d++)
        if (started[d]) pthread_join(threads[d], NULL);

    free(run);
    return NULL;
}

static InitRun* prepareInitRun(void)
{
    InitRun* run = (InitRun*)calloc(1, sizeof(InitRun));
    if (!run) return NULL;
    run->modelIndex = activeModelIndex;

    for (int d = 0; d < NUM_DOMAINS; d++)
    {
        DomainJobInput* in = (DomainJobInput*)calloc(1, sizeof(DomainJobInput));
        in->domain = (Domain)d;
        in->modelIndex = activeModelIndex;
        in->learnedText = buildLearnedTrainingText(d, &in->learnedCount, &in->learnedHash);
        run->inputs[d] = in;
    }
    return run;
}

static void resetDomainStates(void)
{
    pthread_mutex_lock(&stateMutex);
    for (int d = 0; d < NUM_DOMAINS; d++)
    {
        domainReady[d] = false;
        memset(&domainProgress[d], 0, sizeof(DomainProgress));
    }
    cancelRequested = false;
    pthread_mutex_unlock(&stateMutex);
}

// Knowledge base: every corpus Q&A pair, then taught examples on top.
static void loadKnowledge(void)
{
    double t0 = monotonicSeconds();
    initKnowledgeBase();

    char* base = loadFileOrSeed(CORPUS_BASE_PATH, BASE_SEED_CORPUS);
    int total = addKnowledgeFromCorpusText(base, KNOWLEDGE_DOMAIN_GENERAL, KNOWLEDGE_CORPUS);
    free(base);

    for (int d = 0; d < NUM_DOMAINS; d++)
    {
        char* text = loadFileOrSeed(domainCorpusPaths[d], domainSeed(d));
        total += addKnowledgeFromCorpusText(text, d, KNOWLEDGE_CORPUS);
        free(text);
    }
    if (corpora[DOMAIN_CODING].sourceText)
        addKnowledgeLexiconText(corpora[DOMAIN_CODING].sourceText);

    rebuildKnowledgeIndex();
    initLearning();

    printf("engine: knowledge base ready: %d corpus answers, %d taught (%.2fs)\n",
           total, getLearnedCount(), monotonicSeconds() - t0);

    pthread_mutex_lock(&stateMutex);
    knowledgeLoaded = true;
    pthread_mutex_unlock(&stateMutex);
}

static void startDomainTraining(void)
{
    InitRun* run = prepareInitRun();
    if (!run) return;
    resetDomainStates();
    initThreadRunning = pthread_create(&initThread, NULL, initThreadFunc, run) == 0;
    if (!initThreadRunning) initThreadFunc(run);
}

static void stopBackgroundWork(void);

void startEngineInitAsync(void)
{
    srand((unsigned int)time(NULL));
    rngSeed(globalRng(), (uint64_t)time(NULL));
    loadCorpora();
    loadKnowledge();
    startDomainTraining();
}

void initEngine(void)
{
    startEngineInitAsync();
    if (initThreadRunning)
    {
        pthread_join(initThread, NULL);
        initThreadRunning = false;
    }
}

// ---- Fine-tuning while the app runs ----------------------------------------------

#define FINE_TUNE_IDLE_SECONDS 15.0  // wait this long after the last teaching...
#define FINE_TUNE_BATCH 3            // ...or until this many are waiting

typedef struct
{
    Domain domain;
    int modelIndex;
    DomainModel copy;
    char* learnedText;
    int learnedCount;
    uint32_t learnedHash;
    bool ok;
} FineTuneRun;

static bool fineTunePending[NUM_DOMAINS];
static int fineTunePendingCount = 0;
static double lastTeachTime = 0.0;
static pthread_t fineTuneThread;
static bool fineTuneRunning = false;
static FineTuneRun* fineTuneRun = NULL;
static bool fineTuneDone = false; // guarded by stateMutex

void requestFineTune(int domain)
{
    if (domain < 0 || domain >= NUM_DOMAINS)
    {
        for (int d = 0; d < NUM_DOMAINS; d++) fineTunePending[d] = true;
    }
    else
    {
        fineTunePending[domain] = true;
    }
    fineTunePendingCount++;
    lastTeachTime = monotonicSeconds();
}

bool hasPendingLearning(void)
{
    return fineTuneRunning || fineTunePendingCount > 0;
}

static void* fineTuneThreadFunc(void* arg)
{
    FineTuneRun* run = (FineTuneRun*)arg;
    const ModelConfig* config = getModelConfigAt(run->modelIndex);
    char cachePath[256];
    buildCachePath(cachePath, sizeof(cachePath), run->domain, config);

    run->ok = fineTuneModel(run->domain, &run->copy, config, &corpora[run->domain],
                            run->learnedText, run->learnedCount, run->learnedHash, cachePath);
    setProgressFinished(run->domain);

    pthread_mutex_lock(&stateMutex);
    fineTuneDone = true;
    pthread_mutex_unlock(&stateMutex);
    return NULL;
}

static void finishFineTune(bool install)
{
    if (!fineTuneRunning) return;
    pthread_join(fineTuneThread, NULL);
    fineTuneRunning = false;

    FineTuneRun* run = fineTuneRun;
    fineTuneRun = NULL;
    pthread_mutex_lock(&stateMutex);
    fineTuneDone = false;
    pthread_mutex_unlock(&stateMutex);
    if (!run) return;

    if (install && run->ok && run->modelIndex == activeModelIndex)
    {
        // Swap the fine-tuned weights in. Generation only happens on this
        // (main) thread, so nothing is using the old ones right now.
        DomainModel* live = &models[run->domain];
        freeDomainModelTensors(live, false);
        live->tokens = run->copy.tokens;
        live->positions = run->copy.positions;
        live->attention = run->copy.attention;
        live->network = run->copy.network;
        live->info = run->copy.info;
        printf("engine: [%s] installed fine-tuned weights (%d taught examples)\n",
               domainNames[run->domain], run->learnedCount);
    }
    else
    {
        freeNetwork(&run->copy.network);
        freeEmbeddingTable(&run->copy.tokens);
        freeEmbeddingTable(&run->copy.positions);
        freeAttentionLayer(&run->copy.attention);
    }

    free(run->learnedText);
    free(run);
}

void updateEngine(void)
{
    if (fineTuneRunning)
    {
        pthread_mutex_lock(&stateMutex);
        bool done = fineTuneDone;
        pthread_mutex_unlock(&stateMutex);
        if (done) finishFineTune(true);
        return;
    }

    if (fineTunePendingCount == 0) return;
    if (monotonicSeconds() - lastTeachTime < FINE_TUNE_IDLE_SECONDS && fineTunePendingCount < FINE_TUNE_BATCH) return;

    for (int i = 0; i < NUM_DOMAINS; i++)
    {
        Domain d = (Domain)i;
        if (!fineTunePending[d]) continue;
        if (!isDomainReady(d)) return; // wait for initial training to finish

        fineTunePending[d] = false;

        FineTuneRun* run = (FineTuneRun*)calloc(1, sizeof(FineTuneRun));
        if (!run) return;
        run->domain = d;
        run->modelIndex = activeModelIndex;
        run->learnedText = buildLearnedTrainingText(d, &run->learnedCount, &run->learnedHash);
        if (run->learnedCount == 0 || run->learnedHash == models[d].info.learnedHash ||
            !copyDomainModel(&run->copy, &models[d]))
        {
            free(run->learnedText);
            free(run);
            continue;
        }
        run->copy.tokenizer = models[d].tokenizer; // shared, read-only

        fineTuneRun = run;
        fineTuneRunning = pthread_create(&fineTuneThread, NULL, fineTuneThreadFunc, run) == 0;
        if (!fineTuneRunning)
        {
            fineTuneRun = NULL;
            freeNetwork(&run->copy.network);
            freeEmbeddingTable(&run->copy.tokens);
            freeEmbeddingTable(&run->copy.positions);
            freeAttentionLayer(&run->copy.attention);
            free(run->learnedText);
            free(run);
        }
        return; // one domain at a time
    }

    fineTunePendingCount = 0;
}

static void stopBackgroundWork(void)
{
    pthread_mutex_lock(&stateMutex);
    cancelRequested = true;
    pthread_mutex_unlock(&stateMutex);

    finishFineTune(false);
    if (initThreadRunning)
    {
        pthread_join(initThread, NULL);
        initThreadRunning = false;
    }
}

static void freeAllDomainState(void)
{
    for (int d = 0; d < NUM_DOMAINS; d++)
    {
        setDomainReady((Domain)d, false);
        freeDomainModelTensors(&models[d], true);
    }
    clearKnowledgeTokenCaches();
}

void freeEngine(void)
{
    stopBackgroundWork();
    freeAllDomainState();
    for (int d = 0; d < NUM_DOMAINS; d++) freeDomainCorpus(&corpora[d]);
    freeLearning();
    freeKnowledgeBase();
    pthread_mutex_lock(&stateMutex);
    knowledgeLoaded = false;
    pthread_mutex_unlock(&stateMutex);
}

void setActiveModelIndex(int index)
{
    if (index < 0 || index >= NUM_REGISTERED_MODELS) return;
    if (index == activeModelIndex) return;

    pthread_mutex_lock(&stateMutex);
    bool started = knowledgeLoaded;
    pthread_mutex_unlock(&stateMutex);
    if (!started)
    {
        activeModelIndex = index; // picked before startup: nothing to stop yet
        return;
    }

    stopBackgroundWork();
    freeAllDomainState();
    activeModelIndex = index;
    startDomainTraining();
}

// ============================================================================
// Domain classification (keywords, with typo tolerance)
// ============================================================================
// A coarse, easily-tunable keyword classifier -- not a learned decision.
// Lower-cases the prompt and counts substring hits against each domain's
// keyword list; picks whichever domain scores highest. The knowledge base
// search backs it up: a prompt with no keywords that matches a stored
// question ("Why is the sky blue?") takes that entry's domain, and a strong
// match overrides the keywords ("boiling point" isn't about pointers).
//
// Single words were picked for being reasonably distinctive; "mean" is
// left out on purpose ("what do you mean"), and short greeting words are
// matched as whole words elsewhere after "hi" matched inside "this".
static const char* mathKeywords[] = {
    "equation", "solve", "integral", "derivative", "algebra", "calculus",
    "theorem", "proof", "matrix", "vector", "polynomial", "factor",
    "prime number", "square root", "sqrt", "geometry", "limit",
    "fraction", "probability", "quadratic",
    "absolute value", "order of operations", "perfect square",
    "area", "circle", "factorial", "parallel", "median", "divisor", "slope",
    "logarithm", "exponent", "triangle", "angle", " sine", "cosine", "tangent",
    "percent", " ratio", "statistic", "standard deviation", "average", "sequence",
    "multiply", "divide", "subtract", "decimal", "integer", "radius", "volume",
    "perimeter", "binomial", "permutation", "combination", "determinant", "eigen"
};
static const char* physicsKeywords[] = {
    "force", "energy", "velocity", "acceleration", "momentum", "quantum",
    "gravity", "mass", "electric", "magnetic", "wave", "particle",
    "thermodynamics", "friction", "newton", "relativity", "voltage",
    "circuit", "kinetic", "potential energy",
    "weight", "speed", "thermal", "equilibrium", "temperature", "scalar",
    "tide", "pressure", " light", "sound", "photon", " atom", "electron",
    "proton", "neutron", "nuclear", "entropy", " heat", "orbit", "planet",
    "pendulum", "resistance", "electric current", "magnet", "refraction", "lens",
    "doppler", "frequency", "wavelength", "radiation", "torque", "buoyan", "density"
};
static const char* codingKeywords[] = {
    "function", "code", "compile", "python", "c++", "variable",
    "loop", "array", " class ", " def ", " int ", " void ", "#include",
    "print(", "return", "bug", "debug", "algorithm", "program", "syntax",
    "pointer", "recursion",
    "struct", "linked list", "malloc", "string", " git ", " sort", "hash",
    "stack", "queue", "binary search", "big o", "compiler", "memory leak",
    "segfault", "segmentation", "thread", "mutex", "lambda", "dictionary",
    "tuple", "vector<", "std::", "printf", "cmake", "debugger", " api"
};

static int countKeywordHits(const char* lowerText, const char** keywords, int numKeywords)
{
    int hits = 0;
    for (int i = 0; i < numKeywords; i++)
        if (strstr(lowerText, keywords[i]) != NULL) hits++;
    return hits;
}

static int levenshtein(const char* a, int aLen, const char* b, int bLen)
{
    int dp[33][33];
    if (aLen > 32) aLen = 32;
    if (bLen > 32) bLen = 32;

    for (int i = 0; i <= aLen; i++) dp[i][0] = i;
    for (int j = 0; j <= bLen; j++) dp[0][j] = j;

    for (int i = 1; i <= aLen; i++)
    {
        for (int j = 1; j <= bLen; j++)
        {
            int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            int del = dp[i - 1][j] + 1;
            int ins = dp[i][j - 1] + 1;
            int sub = dp[i - 1][j - 1] + cost;
            int best = del < ins ? del : ins;
            if (sub < best) best = sub;
            dp[i][j] = best;
        }
    }
    return dp[aLen][bLen];
}

static int fuzzyThreshold(int wordLen)
{
    if (wordLen <= 4) return 0; // too short to safely fuzzy-match at all
    if (wordLen <= 7) return 1;
    return 2;
}

static bool isFuzzyCandidate(const char* keyword)
{
    if (strlen(keyword) < 5) return false;
    for (const char* p = keyword; *p; p++)
        if (!isalpha((unsigned char)*p)) return false;
    return true;
}

static bool isWordChar(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

static int countFuzzyHits(const char* lowerText, const char** keywords, int numKeywords)
{
    int hits = 0;
    int len = (int)strlen(lowerText);
    int i = 0;

    while (i < len)
    {
        while (i < len && !isWordChar(lowerText[i])) i++;
        int wordStart = i;
        while (i < len && isWordChar(lowerText[i])) i++;

        int wordLen = i - wordStart;
        if (wordLen <= 0) continue;
        int threshold = fuzzyThreshold(wordLen);
        if (threshold <= 0) continue;

        for (int k = 0; k < numKeywords; k++)
        {
            if (!isFuzzyCandidate(keywords[k])) continue;
            int kLen = (int)strlen(keywords[k]);
            int d = levenshtein(lowerText + wordStart, wordLen, keywords[k], kLen);
            // An exact hit was already counted by countKeywordHits.
            if (d > 0 && d <= threshold)
            {
                hits++;
                break; // one fuzzy hit per word
            }
        }
    }
    return hits;
}

#define COUNT_OF(a) (int)(sizeof(a) / sizeof((a)[0]))

static Domain classifyPromptDomain(const char* text, bool* outHadDomainMatch)
{
    // Lowercased, padded with spaces, so keywords written with a leading
    // or trailing space (" git ", " light") only match whole words.
    int len = (int)strlen(text);
    char* lower = (char*)malloc((size_t)len + 3);
    lower[0] = ' ';
    for (int i = 0; i < len; i++)
    {
        char c = (char)tolower((unsigned char)text[i]);
        if (c == '\n' || c == '\t' || c == '\r' || c == '?' || c == ',' || c == '!') c = ' ';
        lower[i + 1] = c;
    }
    lower[len + 1] = ' ';
    lower[len + 2] = '\0';

    int mathScore    = countKeywordHits(lower, mathKeywords, COUNT_OF(mathKeywords))
                     + countFuzzyHits(lower, mathKeywords, COUNT_OF(mathKeywords));
    int physicsScore = countKeywordHits(lower, physicsKeywords, COUNT_OF(physicsKeywords))
                     + countFuzzyHits(lower, physicsKeywords, COUNT_OF(physicsKeywords));
    int codingScore  = countKeywordHits(lower, codingKeywords, COUNT_OF(codingKeywords))
                     + countFuzzyHits(lower, codingKeywords, COUNT_OF(codingKeywords));
    free(lower);

    if (mathScore > physicsScore && mathScore > codingScore)
    {
        if (outHadDomainMatch) *outHadDomainMatch = true;
        return DOMAIN_MATH;
    }
    if (physicsScore > mathScore && physicsScore > codingScore)
    {
        if (outHadDomainMatch) *outHadDomainMatch = true;
        return DOMAIN_PHYSICS;
    }

    // Coding won outright, or a tie (including nothing matching at all).
    if (outHadDomainMatch)
        *outHadDomainMatch = (codingScore > mathScore) && (codingScore > physicsScore);
    return DOMAIN_CODING;
}

// ---- Greetings --------------------------------------------------------------------

static const char* greetingWords[] = { "hi", "hey", "yo", "sup", "howdy", "greetings", "hello" };
static const char* greetingPhrases[] = {
    "good morning", "good afternoon", "good evening",
    "how are you", "how's it going", "hows it going",
    "what's up", "whats up", "what is up"
};
static const char* greetingResponses[] = {
    "Hello! How can I help -- math, physics, or code?",
    "Hi there! What can I help you with today?",
    "Hey! Ask me about math, physics, or coding, happy to help.",
};

static bool hasGreetingWord(const char* lowerText)
{
    int len = (int)strlen(lowerText);
    int i = 0;
    while (i < len)
    {
        while (i < len && !isWordChar(lowerText[i])) i++;
        int wordStart = i;
        while (i < len && isWordChar(lowerText[i])) i++;
        int wordLen = i - wordStart;
        if (wordLen <= 0) continue;
        for (int k = 0; k < COUNT_OF(greetingWords); k++)
        {
            if ((int)strlen(greetingWords[k]) == wordLen &&
                strncmp(lowerText + wordStart, greetingWords[k], (size_t)wordLen) == 0)
                return true;
        }
    }
    return false;
}

static bool isGreeting(const char* text)
{
    int len = (int)strlen(text);
    char* lower = (char*)malloc((size_t)len + 1);
    for (int i = 0; i < len; i++) lower[i] = (char)tolower((unsigned char)text[i]);
    lower[len] = '\0';

    bool result = hasGreetingWord(lower) ||
                  countKeywordHits(lower, greetingPhrases, COUNT_OF(greetingPhrases)) > 0;
    free(lower);
    return result;
}

// ---- Output cleanup ------------------------------------------------------------------

// The corpora are "User: ...\nAssistant: ...\n\n" pairs, so the model knows
// those labels as ordinary text and can run on into a made-up next turn.
// Everything from the first label (or blank line) onward is cut.
static void truncateAtRoleLabel(char* text)
{
    static const char* markers[] = { "User:", "Assistant:", "\n\n", "\nUser", "Domain:" };
    char* cut = NULL;
    for (int i = 0; i < COUNT_OF(markers); i++)
    {
        char* found = strstr(text, markers[i]);
        if (found && (!cut || found < cut)) cut = found;
    }
    if (cut) *cut = '\0';

    int len = (int)strlen(text);
    while (len > 0 && isspace((unsigned char)text[len - 1])) text[--len] = '\0';
}

static void trimLeadingWhitespace(char* text)
{
    int skip = 0;
    while (text[skip] == ' ' || text[skip] == '\n' || text[skip] == '\t' || text[skip] == '\r')
        skip++;
    if (skip > 0)
        memmove(text, text + skip, strlen(text + skip) + 1);
}

static void copyText(char* out, int maxLen, const char* text)
{
    if (maxLen <= 0) return;
    snprintf(out, (size_t)maxLen, "%s", text);
}

// ---- Effort ----------------------------------------------------------------------------

static EffortLevel currentEffort = EFFORT_STANDARD;

void setEffortLevel(EffortLevel level) { currentEffort = level; }
EffortLevel getEffortLevel(void) { return currentEffort; }

const char* effortLevelDisplayName(EffortLevel level)
{
    switch (level)
    {
        case EFFORT_LOW:  return "Low";
        case EFFORT_HIGH: return "High";
        case EFFORT_STANDARD:
        default:          return "Standard";
    }
}

// More effort = more independent drafts to choose from, and longer ones.
static void getEffortParams(EffortLevel level, int* outMaxTokens, int* outDrafts)
{
    switch (level)
    {
        case EFFORT_LOW:  *outMaxTokens = 80;  *outDrafts = 1; break;
        case EFFORT_HIGH: *outMaxTokens = 160; *outDrafts = 4; break;
        case EFFORT_STANDARD:
        default:          *outMaxTokens = 120; *outDrafts = 2; break;
    }
}

// ============================================================================
// Grounded generation
// ============================================================================
//
// The network proposes a distribution over the next token. When the
// knowledge base found answers related to the question, a second "copy"
// distribution follows those answers: each source keeps a cursor into its
// text, and votes for the token that continues it. The two are mixed:
//
//     p(next) = (1 - lambda) * p_network + lambda * p_copy
//
// This is the same idea as copy mechanisms / kNN-augmented language
// models, in miniature. A strong match gives a high lambda, so the reply
// follows the stored answer closely while the network smooths wording; a
// weak match gives a low lambda, so the network mostly writes on its own.
// If the network's own text drifts from a source, the cursor re-anchors on
// the longest matching stretch of recent text, or drops that source.

#define MAX_COPY_SOURCES 3
#define TOP_K 24

typedef struct
{
    const char* text;
    int length;
    int cursor;
    bool lost;
    int misses;     // consecutive generated pieces that didn't follow this source
    double weight;
} CopySource;

static int findTokenIdForPrefix(Tokenizer* t, const char* text)
{
    // Canonical tokenization of the next stretch of source text.
    char chunk[40];
    int n = 0;
    while (text[n] && n < (int)sizeof(chunk) - 1) { chunk[n] = text[n]; n++; }
    chunk[n] = '\0';
    if (n == 0) return -1;

    int tokens[64];
    int count = tokenizeEncode(t, chunk, tokens);
    return count > 0 ? tokens[0] : -1;
}

// Re-anchors a source after the generated text diverged from it: finds the
// longest suffix of `generated` (at least minMatch chars) inside the source.
// With forwardOnly, only positions at or after the cursor count, so a
// phrase that appears twice can't send the cursor back into a loop.
static bool reanchor(CopySource* s, const char* generated, int genLen, int minMatch, bool forwardOnly)
{
    int maxLen = genLen < 48 ? genLen : 48;
    for (int len = maxLen; len >= minMatch; len--)
    {
        const char* suffix = generated + genLen - len;
        int from = forwardOnly ? s->cursor - len + 1 : 0;
        if (from < 0) from = 0;
        for (int pos = from; pos + len <= s->length; pos++)
        {
            if (memcmp(s->text + pos, suffix, (size_t)len) == 0)
            {
                s->cursor = pos + len;
                s->lost = false;
                s->misses = 0;
                return true;
            }
        }
    }
    return false;
}

static int sampleTopK(double* probs, int vocab, double temperature, Rng* rng)
{
    int topIds[TOP_K];
    double topVals[TOP_K];
    int count = 0;

    for (int v = 0; v < vocab; v++)
    {
        double p = probs[v];
        if (count < TOP_K)
        {
            int pos = count++;
            while (pos > 0 && topVals[pos - 1] < p) { topVals[pos] = topVals[pos - 1]; topIds[pos] = topIds[pos - 1]; pos--; }
            topVals[pos] = p;
            topIds[pos] = v;
        }
        else if (p > topVals[TOP_K - 1])
        {
            int pos = TOP_K - 1;
            while (pos > 0 && topVals[pos - 1] < p) { topVals[pos] = topVals[pos - 1]; topIds[pos] = topIds[pos - 1]; pos--; }
            topVals[pos] = p;
            topIds[pos] = v;
        }
    }
    if (count == 0) return 0;
    if (temperature <= 0.01) return topIds[0];

    // Temperature on log-probabilities, then sample.
    double weights[TOP_K];
    double maxLog = log(topVals[0] > 1e-300 ? topVals[0] : 1e-300);
    double total = 0.0;
    for (int i = 0; i < count; i++)
    {
        double lp = log(topVals[i] > 1e-300 ? topVals[i] : 1e-300);
        weights[i] = exp((lp - maxLog) / temperature);
        total += weights[i];
    }
    double r = rngUniform(rng) * total;
    for (int i = 0; i < count; i++)
    {
        r -= weights[i];
        if (r <= 0.0) return topIds[i];
    }
    return topIds[count - 1];
}

typedef struct
{
    int* context;       // token ids currently in the window
    int length;
    double* X;          // contextLen x dim embeddings of the window
} GenState;

// (Re)computes attention over the whole window.
static const double* recomputeWindow(DomainModel* m, GenState* g)
{
    int dim = m->tokens.embeddingDim;
    embedSequence(m, g->context, g->length, g->X);
    const double* out = attentionForward(&m->attention, g->X, g->length);
    return &out[(g->length - 1) * dim];
}

// Appends a token; when the window is full, keeps its last three quarters
// and recomputes (positions are absolute within the window, so cached keys
// can't simply slide).
static const double* appendToken(DomainModel* m, GenState* g, int token, int contextLen)
{
    int dim = m->tokens.embeddingDim;
    if (g->length == contextLen)
    {
        int keep = contextLen * 3 / 4;
        memmove(g->context, g->context + (g->length - keep), sizeof(int) * (size_t)keep);
        g->length = keep;
        g->context[g->length++] = token;
        return recomputeWindow(m, g);
    }

    int row = g->length;
    g->context[g->length++] = token;
    const double* tv = getEmbedding(&m->tokens, token);
    const double* pv = getEmbedding(&m->positions, row);
    double* x = &g->X[row * dim];
    for (int e = 0; e < dim; e++) x[e] = tv[e] + pv[e];
    return attentionForwardRow(&m->attention, g->X, row);
}

// One draft. Returns the number of generated tokens; *outMeanLogProb is
// the network's own average log-probability of what was written.
static int generateDraft(Domain d, const char* prompt, CopySource* sources, int sourceCount, double lambda,
                         double temperature, int maxTokens, Rng* rng, char* out, int outSize, double* outMeanLogProb)
{
    DomainModel* m = &models[d];
    const ModelConfig* config = activeModel();
    int contextLen = config->contextLen;
    int dim = config->embeddingDim;
    int vocab = m->tokenizer.vocabSize;

    int promptCount = 0;
    int* promptTokens = encodeText(&m->tokenizer, prompt, &promptCount);
    GenState g;
    g.context = (int*)malloc(sizeof(int) * (size_t)contextLen);
    g.X = (double*)malloc(sizeof(double) * (size_t)contextLen * (size_t)dim);
    double* hidden = (double*)malloc(sizeof(double) * (size_t)dim);
    double* mixed = (double*)malloc(sizeof(double) * (size_t)vocab);
    double* copyDist = (double*)calloc((size_t)vocab, sizeof(double));

    out[0] = '\0';
    *outMeanLogProb = -10.0;
    if (!promptTokens || !g.context || !g.X || !hidden || !mixed || !copyDist || promptCount == 0)
    {
        free(promptTokens); free(g.context); free(g.X); free(hidden); free(mixed); free(copyDist);
        return 0;
    }

    int start = promptCount > contextLen ? promptCount - contextLen : 0;
    g.length = promptCount - start;
    memcpy(g.context, promptTokens + start, sizeof(int) * (size_t)g.length);
    const double* lastOut = recomputeWindow(m, &g);

    for (int s = 0; s < sourceCount; s++) { sources[s].cursor = 0; sources[s].lost = false; sources[s].misses = 0; }
    bool followedAny = false;

    int outLen = 0;
    int generated = 0;
    double logProbSum = 0.0;

    for (int step = 0; step < maxTokens; step++)
    {
        const double* xLast = &g.X[(g.length - 1) * dim];
        for (int e = 0; e < dim; e++) hidden[e] = lastOut[e] + xLast[e];
        const double* probs = feedForwardNetwork(&m->network, hidden);

        // Copy distribution.
        double copyMass = 0.0, stopMass = 0.0;
        int touched[MAX_COPY_SOURCES];
        int touchedCount = 0;
        for (int s = 0; s < sourceCount; s++)
        {
            CopySource* src = &sources[s];
            if (src->lost) continue;
            if (src->cursor >= src->length) { stopMass += src->weight; continue; }
            int tok = findTokenIdForPrefix(&m->tokenizer, src->text + src->cursor);
            if (tok < 0 || tok >= vocab) continue;
            copyDist[tok] += src->weight;
            copyMass += src->weight;
            touched[touchedCount++] = tok;
        }

        // Stop when the sources we're following have ended.
        if (lambda >= 0.5 && stopMass > 0.0 && stopMass >= copyMass && generated > 0)
            break;

        // Full copy strength whenever some source is being followed. (Lost
        // sources don't dilute it: that let the network's own guesses win
        // halfway through an answer.)
        double lambdaEff = (copyMass > 0.0) ? lambda : 0.0;
        for (int v = 0; v < vocab; v++)
            mixed[v] = (1.0 - lambdaEff) * probs[v];
        if (copyMass > 0.0)
        {
            for (int t = 0; t < touchedCount; t++)
            {
                int tok = touched[t];
                if (copyDist[tok] > 0.0)
                {
                    mixed[tok] += lambdaEff * copyDist[tok] / copyMass;
                    copyDist[tok] = 0.0;
                }
            }
        }

        int next = sampleTopK(mixed, vocab, temperature, rng);
        double p = probs[next];
        if (getenv("SAYLA_DEBUG_DRAFT"))
        {
            int copyTok = touchedCount > 0 ? touched[0] : -1;
            printf("  step %d: next=%d '%s' p_model=%.3f mixed=%.3f lambdaEff=%.2f copyTok=%d '%s' mixedCopy=%.3f\n",
                   step, next, m->tokenizer.vocabTable[next], p, mixed[next], lambdaEff, copyTok,
                   copyTok >= 0 ? m->tokenizer.vocabTable[copyTok] : "", copyTok >= 0 ? mixed[copyTok] : 0.0);
        }
        logProbSum += log(p > 1e-12 ? p : 1e-12);
        generated++;

        const char* piece = (next >= 0 && next < vocab) ? m->tokenizer.vocabTable[next] : "";
        int pieceLen = (int)strlen(piece);
        if (outLen + pieceLen >= outSize - 1) break;
        memcpy(out + outLen, piece, (size_t)pieceLen);
        outLen += pieceLen;
        out[outLen] = '\0';

        // Advance or re-anchor each source. If the piece continued at least
        // one source, the text has committed to it: sources that it didn't
        // continue are dropped (they can re-join later on a long match), so
        // two stored answers never get interleaved word by word.
        bool pieceMatchedSource = false;
        for (int s = 0; s < sourceCount; s++)
        {
            CopySource* src = &sources[s];
            if (!src->lost && src->cursor + pieceLen <= src->length &&
                memcmp(src->text + src->cursor, piece, (size_t)pieceLen) == 0)
                pieceMatchedSource = true;
        }

        bool anyFollowing = false;
        for (int s = 0; s < sourceCount; s++)
        {
            CopySource* src = &sources[s];
            if (!src->lost && src->cursor + pieceLen <= src->length &&
                memcmp(src->text + src->cursor, piece, (size_t)pieceLen) == 0)
            {
                src->cursor += pieceLen;
                src->misses = 0;
            }
            else if (!src->lost && pieceMatchedSource)
            {
                src->lost = !reanchor(src, out, outLen, 16, true);
            }
            else if (!src->lost)
            {
                // A small insertion by the network: try to line up further
                // along, otherwise keep the cursor and let the copy vote pull
                // the text back. Too many misses in a row and we stop
                // following this source.
                if (!reanchor(src, out, outLen, 6, true) && ++src->misses >= 3)
                    src->lost = !reanchor(src, out, outLen, 16, false);
            }
            else
            {
                reanchor(src, out, outLen, 16, false);
            }
            if (!src->lost) anyFollowing = true;
        }
        if (anyFollowing) followedAny = true;

        // Grounded text that has lost every source is the network running
        // on by itself; stop and let the caller trim to the last sentence.
        if (lambda >= 0.5 && followedAny && !anyFollowing) break;

        // The model's own end of answer.
        if (strstr(out, "\n\n") || strstr(out, "User:") || strstr(out, "Assistant:")) break;

        lastOut = appendToken(m, &g, next, contextLen);
    }

    *outMeanLogProb = generated > 0 ? logProbSum / generated : -10.0;

    free(promptTokens);
    free(g.context);
    free(g.X);
    free(hidden);
    free(mixed);
    free(copyDist);
    return generated;
}

// ============================================================================
// Answering
// ============================================================================

#define DRAFT_ACCEPT_QUALITY    0.70  // below this, a draft isn't shown
// A made-up word rejects any draft: drafts that follow a strong match have
// a perfect fallback (the stored answer), and a weak match has the hedged
// "related" answer. A draft with no grounding at all must also be
// confident and mention something from the question.
#define DRAFT_MIN_LEXICON_STRONG      0.999
#define DRAFT_MIN_LEXICON_WEAK        0.999
#define DRAFT_MIN_LEXICON_UNGROUNDED  0.999
#define DRAFT_MIN_CONFIDENCE_UNGROUNDED 0.55
#define DRAFT_MIN_CONFIDENCE_WEAK     0.35  // the network must find its own weakly-grounded text likely
#define DRAFT_MIN_REPETITION    0.85
#define DRAFT_MIN_GROUNDING     0.60  // with a strong match, the draft must agree with it...
#define DRAFT_MIN_RELEVANCE     0.40  // ...with a weak one, it must still share much of its content
#define LAMBDA_STRONG           0.93
#define LAMBDA_WEAK             0.45
#define TEMPERATURE_SCALE_STRONG 0.6  // follow a strong match more closely
#define MAX_HITS                6


static Domain lastResponseDomain = DOMAIN_CODING;
static bool lastResponseHadDomainMatch = false;
static ReplyInfo lastReplyInfo = { REPLY_NONE, -1, -1, 0.0f, -1.0f, false };

static const char* unknownResponses[] = {
    "I don't know that one yet. If you know the answer, start your next message with \"Actually,\" and I'll remember it.",
    "That's outside what I've learned so far -- I know math, physics, and coding best. You can teach me: reply with \"Actually,\" and the answer.",
    "I'm not sure about that, and I'd rather not guess. Tell me the answer with \"Actually, ...\" and I'll learn it.",
};

Domain getLastResponseDomain(void) { return lastResponseDomain; }
bool getLastResponseHadDomainMatch(void) { return lastResponseHadDomainMatch; }
ReplyInfo getLastReplyInfo(void) { return lastReplyInfo; }

const char* domainDisplayName(Domain d)
{
    if (d < 0 || d >= NUM_DOMAINS) return "general";
    return domainNames[d];
}

const char* replySourceLabel(ReplySource source)
{
    switch (source)
    {
        case REPLY_GENERATED:    return "generated";
        case REPLY_GROUNDED:     return "from memory";
        case REPLY_RECALLED:     return "recalled";
        case REPLY_RELATED:      return "related answer";
        case REPLY_LEARNED:      return "you taught me";
        case REPLY_CALCULATED:   return "calculated";
        case REPLY_ACKNOWLEDGED: return "learned";
        case REPLY_UNKNOWN:      return "not sure";
        case REPLY_CANNED:       return "canned";
        default:                 return "";
    }
}

static void rememberTopicEntry(int knowledgeId);
static bool replyIsFollowUp = false;

static void finishReply(char* out, int maxLen, const char* text, ReplySource source, int domain,
                        bool hadDomainMatch, int knowledgeId, float score, float quality)
{
    if (text != out) copyText(out, maxLen, text);

    lastReplyInfo.source = source;
    lastReplyInfo.domain = domain;
    lastReplyInfo.knowledgeId = knowledgeId;
    lastReplyInfo.matchScore = score;
    lastReplyInfo.quality = quality;
    lastReplyInfo.followUp = replyIsFollowUp;

    lastResponseDomain = (domain >= 0 && domain < NUM_DOMAINS) ? (Domain)domain : DOMAIN_CODING;
    lastResponseHadDomainMatch = hadDomainMatch;

    bool substantive = source != REPLY_UNKNOWN && source != REPLY_CANNED && source != REPLY_ACKNOWLEDGED;
    recordConversationTurn(domain >= 0 ? domain : (int)lastResponseDomain, substantive && domain >= 0);
    if (substantive && knowledgeId >= 0) rememberTopicEntry(knowledgeId);
}

// ---- Follow-up context ----------------------------------------------------------
// The last question that was answered from the knowledge base on its own
// (not as a follow-up), and the entries already given for it, so "explain
// more", then "and why?", keep searching around the same question without
// repeating an answer. Reset when the chat is cleared.
#define MAX_TOPIC_ENTRIES 8
static char topicQuestion[512] = "";
static int topicEntries[MAX_TOPIC_ENTRIES];
static int topicEntryCount = 0;
static unsigned int topicEpoch = 0;
static const char* replyUserText = NULL;  // the message being answered

static void syncTopicWithChat(void)
{
    unsigned int epoch = getChatHistoryEpoch();
    if (epoch != topicEpoch)
    {
        topicEpoch = epoch;
        topicQuestion[0] = '\0';
        topicEntryCount = 0;
    }
}

static void rememberTopicEntry(int knowledgeId)
{
    syncTopicWithChat();
    if (!replyIsFollowUp && replyUserText != NULL)
    {
        copyText(topicQuestion, sizeof(topicQuestion), replyUserText);
        topicEntryCount = 0;
    }
    if (topicEntryCount < MAX_TOPIC_ENTRIES) topicEntries[topicEntryCount++] = knowledgeId;
}

static bool topicEntryUsed(int knowledgeId)
{
    for (int i = 0; i < topicEntryCount; i++)
        if (topicEntries[i] == knowledgeId) return true;
    return false;
}

// Cached token-free view of an entry for grounding.
static bool entryUsable(const KnowledgeEntry* e, const char* question)
{
    return e && !e->disabled && !isReplyBlocked(question, e->answer);
}

void generateResponse(const char* userText, char* outputBuffer, int maxLen)
{
    Rng* rng = globalRng();
    outputBuffer[0] = '\0';
    replyUserText = userText;
    replyIsFollowUp = false;

    // 1. Corrections ("Actually, ...") teach instead of asking.
    {
        ReplyInfo info;
        if (tryHandleCorrection(userText, outputBuffer, maxLen, &info))
        {
            lastReplyInfo = info;
            return;
        }
    }

    // 2. Plain arithmetic goes to the calculator -- unless the user has
    // taught an answer for this exact question, which always wins.
    {
        char calc[512];
        KnowledgeHit exactHit;
        bool taught = searchKnowledge(userText, KNOWLEDGE_ANY_DOMAIN, &exactHit, 1) == 1 &&
                      exactHit.score >= KNOWLEDGE_EXACT_MATCH &&
                      getKnowledgeEntry(exactHit.entry)->source == KNOWLEDGE_LEARNED &&
                      entryUsable(getKnowledgeEntry(exactHit.entry), userText);
        if (!taught && tryCalculate(userText, calc, sizeof(calc)))
        {
            finishReply(outputBuffer, maxLen, calc, REPLY_CALCULATED, DOMAIN_MATH, true, -1, 1.0f, 1.0f);
            return;
        }
    }

    // 3. Which domain, and what does the knowledge base know about it?
    bool keywordMatch = false;
    Domain d = classifyPromptDomain(userText, &keywordMatch);
    bool keywordFromText = keywordMatch; // before follow-up / retrieval fill it in

    int topic = MEMORY_NO_TOPIC;
    // Greetings ("hello again") are never follow-ups.
    bool followUpCue = !keywordMatch && !isGreeting(userText) &&
                       resolveFollowUpTopic(userText, &topic) && topic >= 0 && topic < NUM_DOMAINS;

    KnowledgeHit hits[MAX_HITS];
    int hitCount = searchKnowledge(userText, KNOWLEDGE_ANY_DOMAIN, hits, MAX_HITS);

    // A follow-up ("explain more") has no content of its own: search with
    // the question it follows, and skip the entries already given for it.
    // A message that finds a usable match on its own ("why is the sky
    // blue?", "what about sunsets?") is answered as asked, and one with
    // words of its own that match nothing ("is it going to rain?") is a
    // new question Sayla doesn't know, whatever words it starts with.
    syncTopicWithChat();
    bool followUp = false;
    bool ownMatch = hitCount > 0 && knowledgeHitIsUsable(&hits[0]);
    if (followUpCue && topicQuestion[0] != '\0' && !ownMatch && countContentWords(userText) == 0)
    {
        followUp = true;
        char combined[1024];
        snprintf(combined, sizeof(combined), "%s %s", topicQuestion, userText);
        KnowledgeHit prevHits[MAX_HITS];
        int prevCount = searchKnowledge(combined, topic, prevHits, MAX_HITS);
        hitCount = 0;
        for (int i = 0; i < prevCount; i++)
        {
            if (topicEntryUsed(prevHits[i].entry)) continue;
            // Carry the earlier question's relevance, slightly discounted.
            prevHits[i].score *= 0.9f;
            hits[hitCount++] = prevHits[i];
        }
        d = (Domain)topic;
        keywordMatch = true;
        printf("engine: follow-up to \"%.50s\", searching in [%s]\n", topicQuestion, domainNames[d]);
    }
    replyIsFollowUp = followUp;

    // Drop blocked answers, and matches too loose to use. (A follow-up's
    // hits come from a combined query, so only their scores are checked.)
    {
        int kept = 0;
        for (int i = 0; i < hitCount; i++)
        {
            const KnowledgeEntry* e = getKnowledgeEntry(hits[i].entry);
            if (!entryUsable(e, userText)) continue;
            bool usable = followUp ? hits[i].score >= KNOWLEDGE_WEAK_MATCH : knowledgeHitIsUsable(&hits[i]);
            if (usable) hits[kept++] = hits[i];
        }
        hitCount = kept;
    }

    const KnowledgeEntry* top = hitCount > 0 ? getKnowledgeEntry(hits[0].entry) : NULL;
    float topScore = hitCount > 0 ? hits[0].score : 0.0f;
    float topCoverage = hitCount > 0 ? hits[0].queryCoverage : 0.0f;
    bool strongMatch = hitCount > 0 &&
                       (followUp ? hits[0].score >= KNOWLEDGE_STRONG_MATCH : knowledgeHitIsStrong(&hits[0]));

    // The matched entry decides the domain when there are no keywords, and
    // overrides them when it's a strong match (keywords are a rough guess:
    // "boiling point" isn't about pointers).
    if (top != NULL && top->domain >= 0 && !followUp && (!keywordMatch || strongMatch))
    {
        d = (Domain)top->domain;
        keywordMatch = true;
    }

    // A general question (greetings, "who are you") answered from the base
    // corpus isn't about any domain, even though some model writes it.
    bool generalTopic = !keywordFromText && !followUp && top != NULL && top->domain < 0;
    int infoDomain = generalTopic ? -1 : (int)d;
    bool domainMatch = keywordMatch && !generalTopic;
    int replyDomain = keywordMatch ? infoDomain : -1;
    printf("engine: \"%.60s\" -> domain %s%s, best match %.2f (covers %.0f%%%s) \"%.50s\"\n", userText,
           replyDomain >= 0 ? domainNames[replyDomain] : "none", (keywordMatch || generalTopic) ? "" : " (no keywords)",
           topScore, topCoverage * 100.0f, strongMatch ? ", strong" : "", top ? top->question : "");

    // 4. Nothing to go on at all.
    if (top == NULL && followUp)
    {
        char reply[700];
        snprintf(reply, sizeof(reply),
                 "That's everything I know about \"%.200s\" so far. Ask me something more specific, "
                 "or teach me: ask the full question, then start your next message with \"Actually,\".",
                 topicQuestion);
        finishReply(outputBuffer, maxLen, reply, REPLY_UNKNOWN, infoDomain, false, -1, 0.0f, -1.0f);
        return;
    }
    if (top == NULL && !keywordMatch)
    {
        if (isGreeting(userText))
        {
            static int greetingRotation = 0;
            const char* reply = greetingResponses[greetingRotation++ % COUNT_OF(greetingResponses)];
            finishReply(outputBuffer, maxLen, reply, REPLY_CANNED, -1, false, -1, 0.0f, -1.0f);
            return;
        }
        static int unknownRotation = 0;
        const char* reply = unknownResponses[unknownRotation++ % COUNT_OF(unknownResponses)];
        finishReply(outputBuffer, maxLen, reply, REPLY_UNKNOWN, -1, false, -1, topScore, -1.0f);
        return;
    }

    ReplySource storedSource = (top && top->source == KNOWLEDGE_LEARNED) ? REPLY_LEARNED : REPLY_RECALLED;
    int topId = hitCount > 0 ? hits[0].entry : -1;

    // 5. Draft with the network (grounded on the matches), when it's ready.
    bool modelReady = isDomainReady(d);
    char best[MAX_GENERATED_TOKENS * 16 + 64];
    best[0] = '\0';
    ReplyQuality bestQuality;
    bestQuality.total = -1.0;
    bestQuality.grounding = -1.0;
    bool bestGrounded = false;

    if (modelReady)
    {
        // Taught answers and strong matches are exact knowledge: use them
        // as-is rather than paraphrasing.
        bool exact = top && ((top->source == KNOWLEDGE_LEARNED && strongMatch) || topScore >= KNOWLEDGE_EXACT_MATCH);

        if (!exact)
        {
            CopySource sources[MAX_COPY_SOURCES];
            int sourceCount = 0;
            for (int i = 0; i < hitCount && sourceCount < MAX_COPY_SOURCES; i++)
            {
                const KnowledgeEntry* e = getKnowledgeEntry(hits[i].entry);
                // Only follow sources nearly as good as the best one.
                if (hits[i].score < hits[0].score * 0.8f) break;
                sources[sourceCount].text = e->answer;
                sources[sourceCount].length = (int)strlen(e->answer);
                sources[sourceCount].weight = hits[i].score;
                sourceCount++;
            }

            double lambda = 0.0;
            if (sourceCount > 0)
                lambda = strongMatch ? LAMBDA_STRONG : LAMBDA_WEAK;

            int maxTokens = 0, drafts = 0;
            getEffortParams(currentEffort, &maxTokens, &drafts);
            static const double temperatures[] = { 0.55, 0.8, 0.4, 0.95 };

            char prompt[4096];
            int promptCap = conversationPromptCapacity(userText);
            char* fullPrompt = (char*)malloc((size_t)promptCap);
            if (fullPrompt)
            {
                buildConversationPrompt(userText, fullPrompt, promptCap);
                // Only the tail matters to the model; keep it bounded.
                size_t plen = strlen(fullPrompt);
                const char* tail = plen > sizeof(prompt) - 1 ? fullPrompt + plen - (sizeof(prompt) - 1) : fullPrompt;
                snprintf(prompt, sizeof(prompt), "%s", tail);
                free(fullPrompt);
            }
            else
            {
                snprintf(prompt, sizeof(prompt), "User: %s\nAssistant: ", userText);
            }

            // The best stored answer is the yardstick for drafts: a strong
            // match must be followed, a weak one must at least be on topic.
            const char* reference = (sourceCount > 0) ? top->answer : NULL;

            for (int attempt = 0; attempt < drafts; attempt++)
            {
                char draft[MAX_GENERATED_TOKENS * 16 + 64];
                double meanLogProb = 0.0;
                double temperature = temperatures[attempt % 4] * (strongMatch && sourceCount > 0 ? TEMPERATURE_SCALE_STRONG : 1.0);
                generateDraft(d, prompt, sources, sourceCount, lambda,
                              temperature, maxTokens, rng, draft, sizeof(draft), &meanLogProb);

                trimLeadingWhitespace(draft);
                truncateAtRoleLabel(draft);
                trimToCompleteSentence(draft);
                if (draft[0] == '\0' || isReplyBlocked(userText, draft)) continue;

                ReplyQuality q = scoreReply(draft, meanLogProb, strongMatch ? reference : NULL);
                if (!strongMatch && reference != NULL)
                    q.grounding = contentOverlap(draft, reference); // relevance only, not part of the total

                bool passes = q.repetition >= DRAFT_MIN_REPETITION;
                if (reference == NULL)
                    passes = passes && q.lexicon >= DRAFT_MIN_LEXICON_UNGROUNDED &&
                             q.confidence >= DRAFT_MIN_CONFIDENCE_UNGROUNDED &&
                             contentOverlap(draft, userText) > 0.0;
                else if (strongMatch)
                    passes = passes && q.lexicon >= DRAFT_MIN_LEXICON_STRONG && q.grounding >= DRAFT_MIN_GROUNDING;
                else
                    passes = passes && q.lexicon >= DRAFT_MIN_LEXICON_WEAK && q.grounding >= DRAFT_MIN_RELEVANCE &&
                             q.confidence >= DRAFT_MIN_CONFIDENCE_WEAK;
                printf("engine:   draft %d (T=%.2f, lambda=%.2f): quality %.2f [lex %.2f conf %.2f rep %.2f end %.2f ground %.2f]%s \"%.70s\"\n",
                       attempt + 1, temperature, lambda, q.total, q.lexicon, q.confidence,
                       q.repetition, q.completeness, q.grounding, passes ? "" : " rejected", draft);
                if (!passes) continue;

                if (q.total > bestQuality.total)
                {
                    bestQuality = q;
                    // Only a draft that follows a strong match is "from
                    // memory"; one steered by a weaker match is the
                    // network's own writing.
                    bestGrounded = sourceCount > 0 && strongMatch;
                    snprintf(best, sizeof(best), "%s", draft);
                }
            }
        }

        bool acceptable = best[0] != '\0' && bestQuality.total >= DRAFT_ACCEPT_QUALITY;

        if (acceptable)
        {
            ReplySource source = bestGrounded ? REPLY_GROUNDED : REPLY_GENERATED;
            finishReply(outputBuffer, maxLen, best, source, infoDomain, domainMatch, topId, topScore, (float)bestQuality.total);
            return;
        }
    }

    // 6. Fall back to what's stored.
    if (top != NULL && strongMatch)
    {
        finishReply(outputBuffer, maxLen, top->answer, storedSource, top->domain >= 0 ? top->domain : infoDomain,
                    domainMatch, topId, topScore, (float)bestQuality.total);
        return;
    }

    if (top != NULL)
    {
        char related[MAX_MESSAGE_LENGTH];
        if (followUp)
            snprintf(related, sizeof(related), "Here's something related that I know, \"%s\":\n\n%s",
                     top->question, top->answer);
        else
            snprintf(related, sizeof(related),
                     "I'm not sure I know that exactly. The closest thing I know is \"%s\":\n\n%s",
                     top->question, top->answer);
        finishReply(outputBuffer, maxLen, related, REPLY_RELATED, top->domain >= 0 ? top->domain : infoDomain,
                    domainMatch, topId, topScore, (float)bestQuality.total);
        return;
    }

    // In-domain question with nothing stored: a decent draft is worth
    // showing, clearly labeled as generated; otherwise be honest.
    if (best[0] != '\0' && bestQuality.total >= DRAFT_ACCEPT_QUALITY)
    {
        finishReply(outputBuffer, maxLen, best, REPLY_GENERATED, infoDomain, domainMatch, -1, topScore, (float)bestQuality.total);
        return;
    }

    static int unknownRotation2 = 0;
    const char* reply = unknownResponses[unknownRotation2++ % COUNT_OF(unknownResponses)];
    if (!modelReady)
    {
        char buf[512];
        snprintf(buf, sizeof(buf), "%s (My %s model is still training, so right now I can only answer from what I've stored.)",
                 reply, domainNames[d]);
        finishReply(outputBuffer, maxLen, buf, REPLY_UNKNOWN, (int)d, false, -1, topScore, -1.0f);
        return;
    }
    finishReply(outputBuffer, maxLen, reply, REPLY_UNKNOWN, (int)d, false, -1, topScore, (float)bestQuality.total);
}

int countTokens(const char* text)
{
    int len = (int)strlen(text);
    if (len == 0) return 0;

    Domain d = classifyPromptDomain(text, NULL);
    if (!isDomainReady(d)) return -1;

    int count = 0;
    int* tokens = encodeText(&models[d].tokenizer, text, &count);
    free(tokens);
    return tokens ? count : -1;
}
