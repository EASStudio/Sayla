// SaylaEval: a command-line harness for Sayla's engine, with no window.
//
//   SaylaEval                       evaluate build/eval_questions.txt
//   SaylaEval --chat                talk to Sayla in the terminal
//   SaylaEval --corpus 50           also ask 50 random training questions
//   SaylaEval --model 0             use MODEL_REGISTRY[0] (default: newest)
//   SaylaEval --effort high         low | standard | high
//   SaylaEval --questions file.txt  another question file
//   SaylaEval --retrieval retrieval_dev.txt
//                                   test knowledge base search only (no
//                                   model needed; runs in a second)
//
// Run it from the folder that holds the corpus files (the same folder the
// app runs from). The first run trains the models, exactly like the app,
// and later runs load them from the cache. Set SAYLA_TRAIN_EPOCHS=n to
// cap training for a quick experiment.
//
// Question file format (see eval_questions.txt):
//   Q: <question>
//   Expect: keyword | another keyword      (or UNKNOWN)
//   Domain: math | physics | coding | base | unknown
//
// Retrieval file format (see retrieval_dev.txt), one per line:
//   <query> | <exact stored question it should find>
//   <query> | -          (nothing should match)

#include "llm/engine.h"
#include "llm/chat_history.h"
#include "llm/knowledge.h"
#include "llm/reply_quality.h"
#include "llm/learning.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct
{
    char question[512];
    char expect[256];
    char domain[32];
} EvalItem;

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  static void sleepSeconds(int s) { Sleep((DWORD)(s * 1000)); }
#else
  #include <unistd.h>
  static void sleepSeconds(int s) { sleep((unsigned)s); }
#endif

static double nowSeconds(void)
{
    return (double)clock() / CLOCKS_PER_SEC;
}

static void lowerInPlace(char* s)
{
    for (; *s; s++) *s = (char)tolower((unsigned char)*s);
}

static void trim(char* s)
{
    char* start = s;
    while (*start == ' ' || *start == '\t') start++;
    if (start != s) memmove(s, start, strlen(start) + 1);
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\r' || s[n - 1] == '\n' || s[n - 1] == '\t')) s[--n] = '\0';
}

static int loadQuestions(const char* path, EvalItem* items, int max)
{
    FILE* f = fopen(path, "rb");
    if (!f) { printf("can't open %s\n", path); return 0; }

    char line[1024];
    int count = 0;
    EvalItem current;
    memset(&current, 0, sizeof(current));

    while (fgets(line, sizeof(line), f))
    {
        trim(line);
        if (strncmp(line, "Q:", 2) == 0)
        {
            if (current.question[0] && count < max) items[count++] = current;
            memset(&current, 0, sizeof(current));
            snprintf(current.question, sizeof(current.question), "%s", line + 2);
            trim(current.question);
        }
        else if (strncmp(line, "Expect:", 7) == 0)
        {
            snprintf(current.expect, sizeof(current.expect), "%s", line + 7);
            trim(current.expect);
        }
        else if (strncmp(line, "Domain:", 7) == 0)
        {
            snprintf(current.domain, sizeof(current.domain), "%s", line + 7);
            trim(current.domain);
        }
    }
    if (current.question[0] && count < max) items[count++] = current;
    fclose(f);
    return count;
}

static bool containsAnyKeyword(const char* reply, const char* expect)
{
    char lowered[4096];
    snprintf(lowered, sizeof(lowered), "%s", reply);
    lowerInPlace(lowered);

    // Split on '|' by hand (strtok_r isn't available everywhere).
    const char* p = expect;
    while (*p)
    {
        const char* bar = strchr(p, '|');
        size_t len = bar ? (size_t)(bar - p) : strlen(p);
        char k[128];
        if (len >= sizeof(k)) len = sizeof(k) - 1;
        memcpy(k, p, len);
        k[len] = '\0';
        trim(k);
        lowerInPlace(k);
        if (k[0] && strstr(lowered, k)) return true;
        if (!bar) break;
        p = bar + 1;
    }
    return false;
}

static void ask(const char* question, char* reply, int replySize, ReplyInfo* info, double* seconds)
{
    addChatMessage(ROLE_USER, question);
    double t0 = nowSeconds();
    generateResponse(question, reply, replySize);
    *seconds = nowSeconds() - t0;
    *info = getLastReplyInfo();
    addAssistantReply(reply, info);
}

static void oneLine(const char* in, char* out, int size)
{
    int o = 0;
    for (const char* p = in; *p && o < size - 1; p++)
        out[o++] = (*p == '\n') ? ' ' : *p;
    out[o] = '\0';
}

#define NUM_SOURCES (REPLY_CANNED + 1)

static char* readWholeFile(const char* path)
{
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* text = (char*)malloc((size_t)(size > 0 ? size : 0) + 1);
    size_t got = text ? fread(text, 1, (size_t)(size > 0 ? size : 0), f) : 0;
    if (text) text[got] = '\0';
    fclose(f);
    return text;
}

// Knowledge base search only: builds the index from the corpus files and
// checks each query's accepted top hit against the expected question.
static int runRetrievalTest(const char* path)
{
    const char* files[] = { CORPUS_BASE_PATH, CORPUS_MATH_PATH, CORPUS_PHYSICS_PATH, CORPUS_CODING_QA_PATH };
    const int domains[] = { KNOWLEDGE_DOMAIN_GENERAL, DOMAIN_MATH, DOMAIN_PHYSICS, DOMAIN_CODING };

    initKnowledgeBase();
    for (int i = 0; i < 4; i++)
    {
        char* text = readWholeFile(files[i]);
        if (!text) { printf("can't open %s (run from the folder with the corpus files)\n", files[i]); continue; }
        addKnowledgeFromCorpusText(text, domains[i], KNOWLEDGE_CORPUS);
        free(text);
    }
    rebuildKnowledgeIndex();

    FILE* f = fopen(path, "rb");
    if (!f) { printf("can't open %s\n", path); freeKnowledgeBase(); return 1; }

    char line[1024];
    int total = 0, passed = 0, strong = 0, negatives = 0, negativesPassed = 0;
    while (fgets(line, sizeof(line), f))
    {
        trim(line);
        char* bar = strchr(line, '|');
        if (line[0] == '#' || bar == NULL) continue;
        *bar = '\0';
        char query[512], expected[512];
        snprintf(query, sizeof(query), "%s", line);
        snprintf(expected, sizeof(expected), "%s", bar + 1);
        trim(query);
        trim(expected);

        KnowledgeHit hits[3];
        int n = searchKnowledge(query, KNOWLEDGE_ANY_DOMAIN, hits, 3);
        bool accepted = n > 0 && knowledgeHitIsUsable(&hits[0]);
        bool isStrong = n > 0 && knowledgeHitIsStrong(&hits[0]);
        const char* found = n > 0 ? getKnowledgeEntry(hits[0].entry)->question : "";

        bool expectNothing = strcmp(expected, "-") == 0;
        bool ok = expectNothing ? !accepted : (accepted && strcmp(found, expected) == 0);
        total++;
        if (ok) passed++;
        if (ok && isStrong && !expectNothing) strong++;
        if (expectNothing) { negatives++; if (ok) negativesPassed++; }

        printf("%s %-52s -> %.2f (covers %3.0f%%)%s %s\n", ok ? "PASS" : "FAIL", query,
               n > 0 ? hits[0].score : 0.0f, n > 0 ? hits[0].queryCoverage * 100.0f : 0.0f,
               accepted ? (isStrong ? " strong" : " weak  ") : " none  ", n > 0 ? found : "");
    }
    fclose(f);

    printf("\n=== Retrieval: %d/%d correct (%.0f%%); %d found as strong matches; %d/%d off-topic queries correctly unmatched ===\n",
           passed, total, total ? 100.0 * passed / total : 0.0, strong, negativesPassed, negatives);
    freeKnowledgeBase();
    return 0;
}

int main(int argc, char** argv)
{
    const char* questionsPath = "eval_questions.txt";
    const char* retrievalPath = NULL;
    int corpusSample = 0;
    bool chat = false;

    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--chat") == 0) chat = true;
        else if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpusSample = atoi(argv[++i]);
        else if (strcmp(argv[i], "--questions") == 0 && i + 1 < argc) questionsPath = argv[++i];
        else if (strcmp(argv[i], "--retrieval") == 0 && i + 1 < argc) retrievalPath = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) setActiveModelIndex(atoi(argv[++i]));
        else if (strcmp(argv[i], "--effort") == 0 && i + 1 < argc)
        {
            const char* e = argv[++i];
            setEffortLevel(strcmp(e, "low") == 0 ? EFFORT_LOW : strcmp(e, "high") == 0 ? EFFORT_HIGH : EFFORT_STANDARD);
        }
        else
        {
            printf("usage: %s [--chat] [--corpus N] [--questions file] [--retrieval file] [--model N] [--effort low|standard|high]\n", argv[0]);
            return 1;
        }
    }

    if (retrievalPath) return runRetrievalTest(retrievalPath);

    printf("SaylaEval: model %s, effort %s\n", getModelConfigAt(getActiveModelIndex())->name,
           effortLevelDisplayName(getEffortLevel()));
    initChatHistory();
    double t0 = nowSeconds();
    initEngine();
    printf("engine ready in %.1f s (CPU time)\n\n", nowSeconds() - t0);

    char reply[4096];
    ReplyInfo info;
    double seconds = 0.0;

    if (chat)
    {
        char line[1024];
        printf("Chat with Sayla. Commands: /new (new chat), /good, /wrong (rate the last reply),\n"
               "/wait (finish any learning in progress), /status, /model N (switch model), /quit\n");
        for (;;)
        {
            printf("\nyou> ");
            fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) break;
            trim(line);
            if (!line[0]) continue;
            if (strcmp(line, "/quit") == 0) break;
            if (strcmp(line, "/new") == 0) { clearChatHistory(); printf("(new chat)\n"); continue; }
            if (strcmp(line, "/wait") == 0)
            {
                // Fine-tuning normally starts after a short idle period;
                // keep ticking the engine until it has run and finished.
                while (hasPendingLearning())
                {
                    updateEngine();
                    sleepSeconds(1);
                }
                printf("(learning finished)\n");
                continue;
            }
            if (strcmp(line, "/status") == 0)
            {
                TrainingProgress p = getTrainingProgress();
                printf("(model %s: %s%s, step %ld/%ld, loss %.3f, %s)\n",
                       getModelConfigAt(getActiveModelIndex())->name,
                       p.isDone ? "ready" : (p.isTraining ? "training " : "loading "),
                       p.isDone ? "" : p.domainName, p.step, p.totalSteps, p.lastLoss,
                       hasPendingLearning() ? "learning pending" : "nothing to learn");
                continue;
            }
            if (strncmp(line, "/model ", 7) == 0)
            {
                int index = atoi(line + 7);
                if (index < 0 || index >= getModelCount()) { printf("(no model %d)\n", index); continue; }
                setActiveModelIndex(index);
                printf("(switched to %s; it loads or trains in the background)\n", getModelConfigAt(index)->name);
                continue;
            }
            if (strcmp(line, "/good") == 0 || strcmp(line, "/wrong") == 0)
            {
                int last = getChatMessageCount() - 1;
                printf("(%s)\n", giveReplyFeedback(last, line[1] == 'g' ? +1 : -1));
                continue;
            }
            ask(line, reply, sizeof(reply), &info, &seconds);
            printf("sayla [%s, %.2fs]> %s\n", replySourceLabel(info.source), seconds, reply);
            updateEngine();
        }
        freeEngine();
        return 0;
    }

    static EvalItem items[512];
    int count = loadQuestions(questionsPath, items, 512);

    int correct = 0;
    int domainTotal[5] = { 0 }, domainCorrect[5] = { 0 };
    const char* domainLabels[5] = { "math", "physics", "coding", "base", "unknown" };
    int sourceCounts[NUM_SOURCES] = { 0 };
    double totalSeconds = 0.0;

    printf("=== %d held-out questions from %s ===\n", count, questionsPath);
    for (int i = 0; i < count; i++)
    {
        clearChatHistory(); // each question on its own
        ask(items[i].question, reply, sizeof(reply), &info, &seconds);
        totalSeconds += seconds;
        if (info.source >= 0 && info.source < NUM_SOURCES) sourceCounts[info.source]++;

        bool expectUnknown = strcmp(items[i].expect, "UNKNOWN") == 0;
        bool ok = expectUnknown
            ? (info.source == REPLY_UNKNOWN)
            : (info.source != REPLY_UNKNOWN && containsAnyKeyword(reply, items[i].expect));
        if (ok) correct++;

        int di = 4;
        for (int k = 0; k < 5; k++) if (strcmp(items[i].domain, domainLabels[k]) == 0) di = k;
        domainTotal[di]++;
        if (ok) domainCorrect[di]++;

        char flat[200];
        oneLine(reply, flat, sizeof(flat));
        printf("%s [%-21s q=%.2f m=%.2f] %s\n      -> %s\n", ok ? "PASS" : "FAIL", replySourceLabel(info.source),
               info.quality, info.matchScore, items[i].question, flat);
    }

    if (count > 0)
    {
        printf("\n=== Held-out result: %d/%d correct (%.0f%%), %.2f s per reply ===\n",
               correct, count, 100.0 * correct / count, totalSeconds / count);
        for (int k = 0; k < 5; k++)
            if (domainTotal[k]) printf("  %-8s %d/%d\n", domainLabels[k], domainCorrect[k], domainTotal[k]);
        printf("  reply sources:");
        for (int s = 1; s < NUM_SOURCES; s++)
            if (sourceCounts[s]) printf(" %s=%d", replySourceLabel((ReplySource)s), sourceCounts[s]);
        printf("\n");
    }

    if (corpusSample > 0)
    {
        // Exact training questions: the reply should carry the stored answer.
        srand(7);
        int total = getKnowledgeCount();
        int asked = 0, faithful = 0, generated = 0;
        printf("\n=== %d training questions (exact wording) ===\n", corpusSample);
        for (int n = 0; n < corpusSample && total > 0; n++)
        {
            const KnowledgeEntry* e = getKnowledgeEntry(rand() % total);
            if (e->source != KNOWLEDGE_CORPUS) continue;
            clearChatHistory();
            ask(e->question, reply, sizeof(reply), &info, &seconds);
            asked++;
            bool same = strstr(reply, e->answer) != NULL || strcmp(reply, e->answer) == 0;
            // Allow the network's paraphrase: count it as faithful when most
            // of the answer's words are there.
            double overlap = contentOverlap(reply, e->answer);
            if (same || overlap >= 0.6) faithful++;
            if (info.source == REPLY_GENERATED || info.source == REPLY_GROUNDED) generated++;
            char flat[160];
            oneLine(reply, flat, sizeof(flat));
            printf("%s [%-21s overlap %.2f] %s\n      -> %s\n", (same || overlap >= 0.6) ? "PASS" : "FAIL",
                   replySourceLabel(info.source), overlap, e->question, flat);
        }
        if (asked > 0)
            printf("\n=== Training questions: %d/%d faithful (%.0f%%), %d written by the network ===\n",
                   faithful, asked, 100.0 * faithful / asked, generated);
    }

    freeEngine();
    return 0;
}
