// Module includes
#include "conversation_memory.h"
#include "chat_history.h"

// Core includes
#include <string.h>
#include <stdlib.h>
#include <ctype.h>

// ---- Topic state ---------------------------------------------------------
// Only touched from the thread that calls generateResponse() (the main
// thread today), same as engine.c's lastResponseDomain, so no mutex.

static int lastTopic = MEMORY_NO_TOPIC;
static int turnsSinceTopic = 0;
static unsigned int seenHistoryEpoch = 0;

void resetConversationMemory(void)
{
    lastTopic = MEMORY_NO_TOPIC;
    turnsSinceTopic = 0;
}

// chat_history bumps its epoch whenever it's cleared. Checking it here
// (instead of having chat_history.c call into this module) means every
// way of clearing the chat -- the sidebar's New chat button, the "new
// chat" voice command, anything added later -- also clears memory, and
// nobody has to remember to call resetConversationMemory() by hand.
static void syncWithHistory(void)
{
    unsigned int epoch = getChatHistoryEpoch();
    if (epoch != seenHistoryEpoch)
    {
        resetConversationMemory();
        seenHistoryEpoch = epoch;
    }
}

void recordConversationTurn(int topic, bool hadTopicMatch)
{
    syncWithHistory();

    if (hadTopicMatch)
    {
        lastTopic = topic;
        turnsSinceTopic = 0;
        return;
    }

    if (lastTopic == MEMORY_NO_TOPIC) return;

    turnsSinceTopic++;
    if (turnsSinceTopic >= MEMORY_FOLLOWUP_MAX_TURNS)
        lastTopic = MEMORY_NO_TOPIC;
}

int getConversationTopic(void)
{
    syncWithHistory();
    return lastTopic;
}

// ---- Follow-up detection ---------------------------------------------------
// Whole-word matching only, for the same reason engine.c's greeting check
// uses it: substring matching turned "hi" into a hit on "this". The
// message is normalized to " word word word " (lowercase, every
// non-alphanumeric run collapsed to one space, padded at both ends), so
// strstr(" it ") can only ever match the whole word "it".
//
// "that" and "this" are deliberately NOT cues: they're too common in
// brand-new questions ("what's the weather like this week"), and real
// follow-ups that use them almost always contain a stronger cue too
// ("explain that", "why is that", "what does that mean").

static const char* followUpWords[] = {
    "it", "its", "they", "them", "those", "these",
    "more", "again", "why", "explain", "elaborate", "clarify", "expand",
    "example", "examples", "another", "continue", "simpler", "simply",
    "mean", "meant", "else", "further", "detail", "details", "instead", "huh"
};

static const char* followUpPhrases[] = {
    "what about", "how about", "go on", "what if", "in other words",
    "how come", "and then"
};

// A message that opens with one of these is continuing a thought.
static const char* followUpOpeners[] = {
    "and", "but", "so", "then", "or", "also"
};

#define COUNT_OF(a) (int)(sizeof(a) / sizeof((a)[0]))

// Writes the normalized form of text into out (which must hold at least
// strlen(text) + 3 bytes). Returns the word count.
static int normalizeWords(const char* text, char* out)
{
    int words = 0;
    int o = 0;
    bool inWord = false;

    out[o++] = ' ';
    for (const char* p = text; *p != '\0'; p++)
    {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c))
        {
            if (!inWord) words++;
            out[o++] = (char)tolower(c);
            inWord = true;
        }
        else if (inWord)
        {
            out[o++] = ' ';
            inWord = false;
        }
    }
    if (inWord) out[o++] = ' ';
    out[o] = '\0';

    return words;
}

static bool containsWord(const char* normalized, const char* word)
{
    char needle[64];
    size_t n = strlen(word);
    if (n + 3 > sizeof(needle)) return false;

    needle[0] = ' ';
    memcpy(needle + 1, word, n);
    needle[n + 1] = ' ';
    needle[n + 2] = '\0';

    return strstr(normalized, needle) != NULL;
}

static bool startsWithWord(const char* normalized, const char* word)
{
    size_t n = strlen(word);
    // normalized always starts with a single space
    return strncmp(normalized + 1, word, n) == 0 && normalized[n + 1] == ' ';
}

static bool looksLikeFollowUp(const char* text)
{
    size_t len = strlen(text);
    char* normalized = (char*)malloc(len + 3);
    if (normalized == NULL) return false;

    int words = normalizeWords(text, normalized);
    bool result = false;

    if (words > 0 && words <= MEMORY_FOLLOWUP_MAX_WORDS)
    {
        for (int i = 0; i < COUNT_OF(followUpWords) && !result; i++)
            result = containsWord(normalized, followUpWords[i]);

        for (int i = 0; i < COUNT_OF(followUpPhrases) && !result; i++)
            result = containsWord(normalized, followUpPhrases[i]); // phrases are space-joined words, same check works

        for (int i = 0; i < COUNT_OF(followUpOpeners) && !result; i++)
            result = startsWithWord(normalized, followUpOpeners[i]);
    }

    free(normalized);
    return result;
}

bool resolveFollowUpTopic(const char* userText, int* outTopic)
{
    syncWithHistory();

    if (lastTopic == MEMORY_NO_TOPIC) return false;
    if (userText == NULL || !looksLikeFollowUp(userText)) return false;

    if (outTopic) *outTopic = lastTopic;
    return true;
}

// ---- Transcript ------------------------------------------------------------

static const char* USER_PREFIX      = "User: ";
static const char* ASSISTANT_PREFIX = "Assistant: ";
static const char* ATTACHMENT_HEADER = "[Attached files]";

// How much of an earlier message goes into the transcript: the typed text
// only (an attachment's file listing and preview would crowd out
// everything else), clipped to MEMORY_MAX_CHARS_PER_MESSAGE at a word
// boundary where possible, with trailing whitespace dropped.
static int clippedLength(const char* text)
{
    int len = (int)strlen(text);

    // input.c's buildMessageWithAttachments() puts the header either at
    // the very start (no typed text) or after a blank line.
    const char* header = strstr(text, ATTACHMENT_HEADER);
    while (header != NULL && header != text &&
           !(header - text >= 2 && header[-1] == '\n' && header[-2] == '\n'))
    {
        header = strstr(header + 1, ATTACHMENT_HEADER);
    }

    if (header == text)
        len = (int)strlen(ATTACHMENT_HEADER); // attachments only -- keep just the header as a marker
    else if (header != NULL)
        len = (int)(header - text);

    if (len > MEMORY_MAX_CHARS_PER_MESSAGE)
    {
        int cut = MEMORY_MAX_CHARS_PER_MESSAGE;
        for (int i = cut; i > cut - 40 && i > 0; i--)
        {
            if (text[i] == ' ') { cut = i; break; }
        }
        len = cut;
    }

    while (len > 0 && isspace((unsigned char)text[len - 1]))
        len--;

    return len;
}

static int messageCost(const ChatMessage* msg)
{
    const char* prefix = (msg->role == ROLE_USER) ? USER_PREFIX : ASSISTANT_PREFIX;
    const char* suffix = (msg->role == ROLE_USER) ? "\n" : "\n\n";
    return (int)strlen(prefix) + clippedLength(msg->text) + (int)strlen(suffix);
}

// chat_history stores at most MAX_MESSAGE_LENGTH-1 chars, so a long
// current message is stored truncated -- still the same message.
static bool isStoredCopyOf(const char* stored, const char* text)
{
    size_t storedLen = strlen(stored);
    size_t textLen = strlen(text);

    if (storedLen > textLen) return false;
    if (strncmp(stored, text, storedLen) != 0) return false;
    return storedLen == textLen || storedLen == (size_t)(MAX_MESSAGE_LENGTH - 1);
}

typedef struct
{
    char* buf;
    int size;
    int len;
} TextWriter;

static void writeText(TextWriter* w, const char* text, int n)
{
    int room = w->size - 1 - w->len;
    if (n > room) n = room;
    if (n <= 0) return;

    memcpy(w->buf + w->len, text, (size_t)n);
    w->len += n;
    w->buf[w->len] = '\0';
}

static void writeString(TextWriter* w, const char* text)
{
    writeText(w, text, (int)strlen(text));
}

int conversationPromptCapacity(const char* currentUserText)
{
    int curLen = currentUserText ? (int)strlen(currentUserText) : 0;
    return curLen + MEMORY_PROMPT_BUDGET + 64;
}

int buildConversationPrompt(const char* currentUserText, char* out, int outSize)
{
    if (out == NULL || outSize <= 0) return 0;
    out[0] = '\0';
    if (currentUserText == NULL) currentUserText = "";

    syncWithHistory();

    int end = getChatMessageCount();
    if (end > 0)
    {
        const ChatMessage* newest = getChatMessage(end - 1);
        if (newest->role == ROLE_USER && isStoredCopyOf(newest->text, currentUserText))
            end--;
    }

    // Walk backward from the newest earlier message, keeping as many as fit
    // the budget. Stops at the first one that doesn't fit, so the kept
    // turns are always a contiguous, most-recent slice.
    int start = end;
    int used = 0;
    int oldestAllowed = end - MEMORY_MAX_MESSAGES;
    if (oldestAllowed < 0) oldestAllowed = 0;

    for (int i = end - 1; i >= oldestAllowed; i--)
    {
        int cost = messageCost(getChatMessage(i));
        if (used + cost > MEMORY_PROMPT_BUDGET) break;
        used += cost;
        start = i;
    }

    TextWriter w = { out, outSize, 0 };

    for (int i = start; i < end; i++)
    {
        const ChatMessage* msg = getChatMessage(i);
        bool isUser = (msg->role == ROLE_USER);

        writeString(&w, isUser ? USER_PREFIX : ASSISTANT_PREFIX);
        writeText(&w, msg->text, clippedLength(msg->text));
        writeString(&w, isUser ? "\n" : "\n\n");
    }

    // The trailing space matters: the tokenizer learned "\nAssistant: "
    // (space included) as one token from the corpora, so ending here puts
    // the model exactly where an answer starts in its training data.
    writeString(&w, USER_PREFIX);
    writeString(&w, currentUserText);
    writeString(&w, "\n");
    writeString(&w, ASSISTANT_PREFIX);

    return w.len;
}
