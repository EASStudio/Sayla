#pragma once

// Core includes
#include <stdbool.h>

// Conversation memory: what lets a reply depend on earlier turns, not
// just the message that was just sent. Two separate mechanisms, because
// the model itself only ever sees contextLen (32) tokens:
//
// 1. Transcript context. buildConversationPrompt() wraps the current
//    message in the same "User: ...\nAssistant: " format the corpora use,
//    preceded by the most recent turns from chat_history. The BPE vocab
//    learned "?\nAssistant: " and "\n\nUser: " as single tokens, so this
//    matches the training data far better than feeding raw user text.
//    With a 32-token window, only the tail of an earlier turn fits next to
//    a short follow-up -- a model with a larger contextLen picks up more
//    of the transcript automatically, with no change here.
//
// 2. Topic carry-over. A follow-up like "explain more" or "why is it
//    negative?" has no domain keywords, so on its own it would get the
//    "outside my range" reply. resolveFollowUpTopic() lets it reuse the
//    domain of the recent conversation instead, as long as the message
//    looks like a follow-up (short, with a follow-up cue word) and the
//    last real domain match was only a few turns ago.
//
// Topics are plain ints (engine.c passes its Domain values) so this module
// doesn't depend on engine.h.
//
// State resets itself when chat_history is cleared (see
// getChatHistoryEpoch()), so "New chat" also starts a fresh memory.

#define MEMORY_NO_TOPIC              -1
#define MEMORY_MAX_MESSAGES          6    // earlier chat messages (3 exchanges) included in the transcript
#define MEMORY_MAX_CHARS_PER_MESSAGE 400  // each earlier message is clipped to this many chars
#define MEMORY_PROMPT_BUDGET         2400 // total chars for the earlier-turns part of the transcript
#define MEMORY_FOLLOWUP_MAX_TURNS    3    // topic carry-over expires after this many unrelated turns
#define MEMORY_FOLLOWUP_MAX_WORDS    15   // longer keyword-less messages are treated as new topics

void resetConversationMemory(void);


int conversationPromptCapacity(const char* currentUserText);

int buildConversationPrompt(const char* currentUserText, char* out, int outSize);

bool resolveFollowUpTopic(const char* userText, int* outTopic);

void recordConversationTurn(int topic, bool hadTopicMatch);

int getConversationTopic(void);
