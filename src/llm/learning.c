// Module includes
#include "learning.h"
#include "knowledge.h"
#include "chat_history.h"

// Core includes
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct
{
    char* question; // normalized
    char* answer;   // normalized
} BlockedReply;

static BlockedReply* blocked = NULL;
static int blockedCount = 0;
static int blockedCapacity = 0;

// ---- Helpers --------------------------------------------------------------------

const char* learnedDomainLabel(int domain)
{
    switch (domain)
    {
        case DOMAIN_MATH:    return "math";
        case DOMAIN_PHYSICS: return "physics";
        case DOMAIN_CODING:  return "coding";
        default:             return "general";
    }
}

static int domainFromLabel(const char* label)
{
    if (strncmp(label, "math", 4) == 0) return DOMAIN_MATH;
    if (strncmp(label, "physics", 7) == 0) return DOMAIN_PHYSICS;
    if (strncmp(label, "coding", 6) == 0) return DOMAIN_CODING;
    return KNOWLEDGE_DOMAIN_GENERAL;
}

static char* dupString(const char* s)
{
    size_t n = strlen(s);
    char* d = (char*)malloc(n + 1);
    if (d) memcpy(d, s, n + 1);
    return d;
}

static uint32_t fnv1a(uint32_t h, const char* s)
{
    for (; *s; s++)
    {
        h ^= (unsigned char)*s;
        h *= 16777619u;
    }
    return h;
}

// One line, trimmed, no format markers -- safe to write into learned.txt.
static void cleanQuestion(const char* in, char* out, int outSize)
{
    int o = 0;
    for (const char* p = in; *p && o < outSize - 1; p++)
    {
        char c = (*p == '\n' || *p == '\r' || *p == '\t') ? ' ' : *p;
        if (c == ' ' && (o == 0 || out[o - 1] == ' ')) continue;
        out[o++] = c;
    }
    while (o > 0 && out[o - 1] == ' ') o--;
    out[o] = '\0';
}

// Keeps line breaks (code answers) but never a blank line, and defuses
// lines that would look like a new record.
static void cleanAnswer(const char* in, char* out, int outSize)
{
    int o = 0;
    bool lineStart = true;
    for (const char* p = in; *p && o < outSize - 3; p++)
    {
        if (*p == '\r') continue;
        if (*p == '\n')
        {
            if (lineStart) continue; // skip blank lines
            out[o++] = '\n';
            lineStart = true;
            continue;
        }
        if (lineStart)
        {
            if (strncmp(p, "User:", 5) == 0 || strncmp(p, "Assistant:", 10) == 0 ||
                strncmp(p, "Domain:", 7) == 0 || strncmp(p, "Blocked:", 8) == 0)
            {
                out[o++] = '-';
                out[o++] = ' ';
            }
            if (o == 0 && (*p == ' ' || *p == '\t')) continue;
        }
        out[o++] = *p;
        lineStart = false;
    }
    while (o > 0 && (out[o - 1] == '\n' || out[o - 1] == ' ')) o--;
    out[o] = '\0';
}

static void timestamp(char* out, int size)
{
    time_t now = time(NULL);
    struct tm* t = localtime(&now);
    if (t) strftime(out, (size_t)size, "%Y-%m-%d %H:%M", t);
    else snprintf(out, (size_t)size, "unknown time");
}

static void appendToFile(const char* path, const char* text)
{
    FILE* f = fopen(path, "ab");
    if (!f)
    {
        printf("[learning] couldn't open %s for writing\n", path);
        return;
    }
    fputs(text, f);
    fclose(f);
}

static void ensureLearnedHeader(void)
{
    FILE* f = fopen(LEARNED_DATA_PATH, "rb");
    if (f) { fclose(f); return; }
    appendToFile(LEARNED_DATA_PATH,
        "# Sayla's learned data. Written by the app when you teach it:\n"
        "#   \"Actually, <answer>\" after a reply adds a Domain/User/Assistant block.\n"
        "#   Clicking Good on a generated reply adds one too.\n"
        "#   Clicking Wrong adds a Blocked block (that answer won't be given for that question).\n"
        "# You can edit or delete blocks by hand; blocks are separated by a blank line.\n"
        "# Newer blocks for the same question win.\n\n");
}

static void logFeedback(const char* kind, const char* question, const char* answer, ReplySource source)
{
    char when[32];
    timestamp(when, sizeof(when));
    size_t size = strlen(question) + strlen(answer) + 128;
    char* line = (char*)malloc(size);
    if (!line) return;
    char q[512], a[1024];
    cleanQuestion(question, q, sizeof(q));
    cleanQuestion(answer, a, sizeof(a));
    snprintf(line, size, "%s  %-10s [%s]  Q: %s | A: %s\n", when, kind, replySourceLabel(source), q, a);
    appendToFile(FEEDBACK_LOG_PATH, line);
    free(line);
}

static void addBlocked(const char* question, const char* answer)
{
    if (blockedCount == blockedCapacity)
    {
        int cap = blockedCapacity ? blockedCapacity * 2 : 32;
        BlockedReply* grown = (BlockedReply*)realloc(blocked, sizeof(BlockedReply) * (size_t)cap);
        if (!grown) return;
        blocked = grown;
        blockedCapacity = cap;
    }
    char nq[512], na[512];
    normalizeKnowledgeText(question, nq, sizeof(nq));
    normalizeKnowledgeText(answer, na, sizeof(na));
    blocked[blockedCount].question = dupString(nq);
    blocked[blockedCount].answer = dupString(na);
    if (blocked[blockedCount].question && blocked[blockedCount].answer) blockedCount++;
}

static int storeLearned(const char* question, const char* answer, int domain)
{
    char q[512];
    static char a[MAX_MESSAGE_LENGTH];
    cleanQuestion(question, q, sizeof(q));
    cleanAnswer(answer, a, sizeof(a));
    if (!q[0] || !a[0]) return -1;

    ensureLearnedHeader();
    size_t size = strlen(q) + strlen(a) + 64;
    char* block = (char*)malloc(size);
    if (block)
    {
        snprintf(block, size, "Domain: %s\nUser: %s\nAssistant: %s\n\n", learnedDomainLabel(domain), q, a);
        appendToFile(LEARNED_DATA_PATH, block);
        free(block);
    }

    return addKnowledgeEntry(q, a, domain, KNOWLEDGE_LEARNED);
}

static void storeBlocked(const char* question, const char* answer)
{
    char q[512];
    static char a[MAX_MESSAGE_LENGTH];
    cleanQuestion(question, q, sizeof(q));
    cleanAnswer(answer, a, sizeof(a));
    if (!q[0] || !a[0]) return;

    ensureLearnedHeader();
    size_t size = strlen(q) + strlen(a) + 64;
    char* block = (char*)malloc(size);
    if (block)
    {
        snprintf(block, size, "Blocked: %s\nAssistant: %s\n\n", q, a);
        appendToFile(LEARNED_DATA_PATH, block);
        free(block);
    }
    addBlocked(q, a);
}

// ---- Loading ------------------------------------------------------------------------

static char* readWholeFile(const char* path)
{
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size < 0) { fclose(f); return NULL; }
    char* buf = (char*)malloc((size_t)size + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)size, f);
    buf[n] = '\0';
    fclose(f);

    // Normalize \r\n.
    size_t o = 0;
    for (size_t i = 0; i < n; i++)
        if (buf[i] != '\r') buf[o++] = buf[i];
    buf[o] = '\0';
    return buf;
}

void initLearning(void)
{
    freeLearning();

    char* text = readWholeFile(LEARNED_DATA_PATH);
    if (!text) return;

    int learned = 0, blocks = 0;
    char* p = text;
    while (*p)
    {
        // One block: up to the next blank line.
        char* end = strstr(p, "\n\n");
        char* next;
        if (end) { *end = '\0'; next = end + 2; }
        else { next = p + strlen(p); }

        int domain = KNOWLEDGE_DOMAIN_GENERAL;
        char* question = NULL;
        char* answer = NULL;
        bool isBlocked = false;

        char* line = p;
        while (line && *line)
        {
            char* nl = strchr(line, '\n');
            if (nl) *nl = '\0';

            if (strncmp(line, "Domain:", 7) == 0)
            {
                char* v = line + 7;
                while (*v == ' ') v++;
                domain = domainFromLabel(v);
            }
            else if (strncmp(line, "User:", 5) == 0) { question = line + 5; }
            else if (strncmp(line, "Blocked:", 8) == 0) { question = line + 8; isBlocked = true; }
            else if (strncmp(line, "Assistant:", 10) == 0)
            {
                // The answer runs to the end of the block (later lines
                // haven't been split yet), so undo this line's cut.
                if (nl) *nl = '\n';
                answer = line + 10;
                char* tail = answer + strlen(answer);
                while (tail > answer && (tail[-1] == '\n' || tail[-1] == ' ')) *--tail = '\0';
                break;
            }
            line = nl ? nl + 1 : NULL;
        }

        if (question && answer)
        {
            while (*question == ' ') question++;
            while (*answer == ' ') answer++;
            if (isBlocked) { addBlocked(question, answer); blocks++; }
            else if (addKnowledgeEntry(question, answer, domain, KNOWLEDGE_LEARNED) >= 0) learned++;
        }
        p = next;
        while (*p == '\n') p++;
    }

    free(text);
    printf("[learning] loaded %d taught answer(s) and %d blocked answer(s) from %s\n", learned, blocks, LEARNED_DATA_PATH);
}

void freeLearning(void)
{
    for (int i = 0; i < blockedCount; i++)
    {
        free(blocked[i].question);
        free(blocked[i].answer);
    }
    free(blocked);
    blocked = NULL;
    blockedCount = blockedCapacity = 0;
}

int getLearnedCount(void)
{
    int count = 0;
    for (int i = 0; i < getKnowledgeCount(); i++)
    {
        const KnowledgeEntry* e = getKnowledgeEntry(i);
        if (e->source == KNOWLEDGE_LEARNED && !e->disabled) count++;
    }
    return count;
}

char* buildLearnedTrainingText(int domain, int* outCount, uint32_t* outHash)
{
    int total = getKnowledgeCount();
    size_t size = 1;
    int selected = 0;

    // Newest first, up to the cap.
    int* ids = (int*)malloc(sizeof(int) * (size_t)(total > 0 ? total : 1));
    if (!ids) { *outCount = 0; *outHash = 0; return NULL; }

    for (int i = total - 1; i >= 0 && selected < MAX_LEARNED_PER_TRAINING; i--)
    {
        const KnowledgeEntry* e = getKnowledgeEntry(i);
        if (e->source != KNOWLEDGE_LEARNED || e->disabled) continue;
        if (e->domain != domain && e->domain != KNOWLEDGE_DOMAIN_GENERAL) continue;
        if (isReplyBlocked(e->question, e->answer)) continue;
        ids[selected++] = i;
        size += strlen(e->question) + strlen(e->answer) + 32;
    }

    char* text = (char*)malloc(size);
    uint32_t hash = 2166136261u;
    if (text)
    {
        size_t o = 0;
        text[0] = '\0';
        // Write oldest first so the text is stable as new entries arrive.
        for (int k = selected - 1; k >= 0; k--)
        {
            const KnowledgeEntry* e = getKnowledgeEntry(ids[k]);
            int n = snprintf(text + o, size - o, "User: %s\nAssistant: %s\n\n", e->question, e->answer);
            if (n < 0 || (size_t)n >= size - o) break;
            o += (size_t)n;
        }
        hash = fnv1a(hash, text);
    }

    free(ids);
    *outCount = selected;
    *outHash = selected > 0 ? hash : 0;
    return text;
}

// ---- Blocking ------------------------------------------------------------------------

static int splitOnSpaces(const char* s, char words[][32], int maxWords)
{
    int n = 0;
    while (*s && n < maxWords)
    {
        while (*s == ' ') s++;
        if (!*s) break;
        int len = 0;
        while (*s && *s != ' ')
        {
            if (len < 31) words[n][len++] = *s;
            s++;
        }
        words[n][len] = '\0';
        n++;
    }
    return n;
}

static bool isFillerWord(const char* w)
{
    static const char* filler[] = {
        "a", "an", "the", "is", "are", "was", "what", "whats", "how", "do", "does", "did",
        "can", "could", "would", "you", "me", "i", "please", "tell", "explain", "about",
        "of", "to", "for", "it", "its", "this", "that", "my", "your", "give", "show",
        "define", "describe", "mean", "means", "really", "exactly", "again", "so", "ok",
        "okay", "hey", "hi", "just", "quick", "quickly", "briefly", "simply", "some"
    };
    for (size_t i = 0; i < sizeof(filler) / sizeof(filler[0]); i++)
        if (strcmp(w, filler[i]) == 0) return true;
    return false;
}

static bool containsWord(char words[][32], int n, const char* w)
{
    for (int i = 0; i < n; i++)
        if (strcmp(words[i], w) == 0) return true;
    return false;
}

// Two (normalized) questions ask the same thing when they differ only by
// filler words: "what's a fraction" / "what is a fraction, please". A
// question that adds a real word ("... in kelvin") asks something else,
// so blocking an answer to one doesn't block it for the other.
static bool similarQuestions(const char* a, const char* b)
{
    if (strcmp(a, b) == 0) return true;

    char wa[64][32], wb[64][32];
    int na = splitOnSpaces(a, wa, 64);
    int nb = splitOnSpaces(b, wb, 64);
    if (na == 0 || nb == 0) return false;

    for (int i = 0; i < na; i++)
        if (!containsWord(wb, nb, wa[i]) && !isFillerWord(wa[i])) return false;
    for (int j = 0; j < nb; j++)
        if (!containsWord(wa, na, wb[j]) && !isFillerWord(wb[j])) return false;
    return true;
}

bool isReplyBlocked(const char* question, const char* answer)
{
    if (blockedCount == 0) return false;

    char nq[512], na[512];
    normalizeKnowledgeText(question, nq, sizeof(nq));
    normalizeKnowledgeText(answer, na, sizeof(na));

    for (int i = 0; i < blockedCount; i++)
    {
        bool sameAnswer = strcmp(na, blocked[i].answer) == 0 ||
                          (strlen(na) >= 60 && strncmp(na, blocked[i].answer, 60) == 0);
        if (sameAnswer && similarQuestions(nq, blocked[i].question)) return true;
    }
    return false;
}

// ---- Corrections -----------------------------------------------------------------------

static const char* correctionBody(const char* text)
{
    static const char* prefixes[] = {
        "actually,", "actually:", "actually -", "actually ", "correction:", "correction,",
        "the correct answer is", "the right answer is", "that's wrong,", "thats wrong,",
        "wrong,", "no, the answer is", "no, it's", "no, it is"
    };

    while (*text == ' ') text++;
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); i++)
    {
        size_t n = strlen(prefixes[i]);
        bool match = true;
        for (size_t k = 0; k < n; k++)
        {
            if (tolower((unsigned char)text[k]) != prefixes[i][k]) { match = false; break; }
        }
        if (!match) continue;

        const char* body = text + n;
        while (*body == ' ' || *body == ':' || *body == ',' || *body == '-') body++;
        return body;
    }
    return NULL;
}

static bool looksLikeQuestion(const char* body)
{
    size_t len = strlen(body);
    while (len > 0 && isspace((unsigned char)body[len - 1])) len--;
    if (len > 0 && body[len - 1] == '?') return true;

    static const char* starters[] = {
        "what ", "how ", "why ", "when ", "where ", "who ", "which ", "can you", "could you",
        "is ", "are ", "does ", "do ", "tell me", "explain"
    };
    for (size_t i = 0; i < sizeof(starters) / sizeof(starters[0]); i++)
    {
        size_t n = strlen(starters[i]);
        bool match = true;
        for (size_t k = 0; k < n; k++)
        {
            if (tolower((unsigned char)body[k]) != starters[i][k]) { match = false; break; }
        }
        if (match) return true;
    }
    return false;
}

bool tryHandleCorrection(const char* userText, char* out, int maxLen, ReplyInfo* info)
{
    const char* body = correctionBody(userText);
    if (body == NULL || looksLikeQuestion(body)) return false;

    // The current message is already the newest history entry. Find the
    // last real reply before it (skipping earlier acknowledgements), and
    // the question that reply answered.
    int count = getChatMessageCount();
    int replyIndex = -1;
    for (int i = count - 2; i >= 0; i--)
    {
        const ChatMessage* m = getChatMessage(i);
        if (m->role != ROLE_ASSISTANT) continue;
        if (m->info.source == REPLY_ACKNOWLEDGED) continue;
        replyIndex = i;
        break;
    }

    int questionIndex = -1;
    for (int i = replyIndex - 1; i >= 0; i--)
    {
        const ChatMessage* m = getChatMessage(i);
        if (m->role == ROLE_USER && correctionBody(m->text) == NULL) { questionIndex = i; break; }
    }

    info->source = REPLY_ACKNOWLEDGED;
    info->domain = -1;
    info->knowledgeId = -1;
    info->matchScore = 0.0f;
    info->quality = -1.0f;
    info->followUp = false;

    if (replyIndex < 0 || questionIndex < 0 || strlen(body) < 2)
    {
        snprintf(out, (size_t)maxLen,
                 "Thanks! Ask me the question first, then start your next message with \"Actually,\" "
                 "and the right answer, and I'll remember it.");
        return true;
    }

    // "explain more" isn't a question an answer can be stored under.
    if (getChatMessage(replyIndex)->info.followUp)
    {
        snprintf(out, (size_t)maxLen,
                 "Thanks! I can only learn answers to complete questions. Ask the whole question, "
                 "then start your next message with \"Actually,\" and the answer.");
        return true;
    }

    const ChatMessage* reply = getChatMessage(replyIndex);
    const ChatMessage* question = getChatMessage(questionIndex);

    // Capitalize and end with punctuation.
    char answer[MAX_MESSAGE_LENGTH];
    snprintf(answer, sizeof(answer), "%s", body);
    size_t alen = strlen(answer);
    while (alen > 0 && isspace((unsigned char)answer[alen - 1])) answer[--alen] = '\0';
    if (alen > 0) answer[0] = (char)toupper((unsigned char)answer[0]);
    if (alen > 0 && alen < sizeof(answer) - 1 && strchr(".!?;}", answer[alen - 1]) == NULL)
    {
        answer[alen++] = '.';
        answer[alen] = '\0';
    }

    int domain = reply->info.domain;
    if (domain < 0 || domain >= NUM_DOMAINS) domain = KNOWLEDGE_DOMAIN_GENERAL;

    // Don't let the old answer come back for this question.
    char oldNorm[512], newNorm[512];
    normalizeKnowledgeText(reply->text, oldNorm, sizeof(oldNorm));
    normalizeKnowledgeText(answer, newNorm, sizeof(newNorm));
    if (strcmp(oldNorm, newNorm) != 0 && reply->info.source != REPLY_UNKNOWN && reply->info.source != REPLY_CANNED)
        storeBlocked(question->text, reply->text);

    int id = storeLearned(question->text, answer, domain);
    logFeedback("taught", question->text, answer, REPLY_LEARNED);
    requestFineTune(domain);

    info->domain = domain;
    info->knowledgeId = id;

    char shortQ[120];
    cleanQuestion(question->text, shortQ, sizeof(shortQ));
    if (strlen(question->text) > 100) memcpy(shortQ + 96, "...", 4);
    snprintf(out, (size_t)maxLen, "Got it, thanks! Next time you ask \"%s\", I'll use that answer.", shortQ);
    return true;
}

// ---- Good / Wrong feedback ---------------------------------------------------------------

const char* giveReplyFeedback(int messageIndex, int rating)
{
    const ChatMessage* reply = getChatMessage(messageIndex);
    if (reply == NULL || reply->role != ROLE_ASSISTANT) return "Nothing to rate.";
    if (reply->feedback == rating) return "Already noted.";

    const ChatMessage* question = NULL;
    for (int i = messageIndex - 1; i >= 0; i--)
    {
        const ChatMessage* m = getChatMessage(i);
        if (m->role == ROLE_USER) { question = m; break; }
    }
    if (question == NULL) return "Nothing to rate.";

    setChatMessageFeedback(messageIndex, rating);
    ReplySource source = reply->info.source;

    if (rating > 0)
    {
        logFeedback("good", question->text, reply->text, source);
        if ((source == REPLY_GENERATED || source == REPLY_GROUNDED || source == REPLY_RELATED) &&
            !reply->info.followUp)
        {
            int domain = reply->info.domain;
            if (domain < 0 || domain >= NUM_DOMAINS) domain = KNOWLEDGE_DOMAIN_GENERAL;

            // A "related" reply starts with a hedge; store just the answer.
            const char* text = reply->text;
            const char* marker = strstr(text, "\n\n");
            if (source == REPLY_RELATED && marker) text = marker + 2;

            storeLearned(question->text, text, domain);
            requestFineTune(domain);
            return "Thanks! I'll keep that answer for this question.";
        }
        return "Thanks for the feedback!";
    }

    logFeedback("wrong", question->text, reply->text, source);
    if (source == REPLY_CALCULATED || source == REPLY_ACKNOWLEDGED || source == REPLY_CANNED)
        return "Noted. Start your next message with \"Actually,\" to tell me what I got wrong.";

    storeBlocked(question->text, reply->text);
    if (reply->info.knowledgeId >= 0 && source == REPLY_LEARNED)
        disableKnowledgeEntry(reply->info.knowledgeId);

    return "Got it, I won't give that answer to this question again. "
           "Start your next message with \"Actually,\" to teach me the right one.";
}
