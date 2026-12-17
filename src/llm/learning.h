#pragma once

// Module includes
#include "engine.h"

// Core includes
#include <stdbool.h>
#include <stdint.h>

// How Sayla learns from you.
//
// Three signals, all saved to learned.txt next to the corpora:
// - "Actually, <right answer>" right after a reply teaches the answer to
//   the question you just asked.
// - Good (thumbs up) on a generated reply keeps it as a good answer.
// - Wrong (thumbs down) blocks that answer for that question.
//
// A taught answer is used immediately: it goes straight into the knowledge
// base, so the next time the question comes up, Sayla answers with it. It
// also queues a background fine-tuning pass (engine.c) that trains the
// domain model on everything taught so far, mixed with a replay of its
// original corpus so it doesn't forget what it already knew.

#define LEARNED_DATA_PATH "learned.txt"
#define FEEDBACK_LOG_PATH "feedback_log.txt"
#define MAX_LEARNED_PER_TRAINING 400 // newest taught examples used per fine-tuning pass

// Reads learned.txt into the knowledge base (call after the corpora are
// loaded and indexed). Safe to call when the file doesn't exist.
void initLearning(void);
void freeLearning(void);

int getLearnedCount(void);

// Training text ("User: ...\nAssistant: ...\n\n" blocks) of the taught
// examples for a domain, plus general ones. Returns a malloc'd string the
// caller frees; *outCount and *outHash describe its contents.
char* buildLearnedTrainingText(int domain, int* outCount, uint32_t* outHash);

// If userText corrects the previous reply ("Actually, ..."), stores the
// correction, writes a short acknowledgement into out, and returns true.
bool tryHandleCorrection(const char* userText, char* out, int maxLen, ReplyInfo* info);

// Good (+1) or Wrong (-1) on the assistant reply at chat index.
// Returns a short message to show the user (never NULL).
const char* giveReplyFeedback(int messageIndex, int rating);

// True if Wrong was clicked on this answer for this (or a very
// similar) question.
bool isReplyBlocked(const char* question, const char* answer);

// Domain value <-> label used in learned.txt ("math", "physics", "coding", "general").
const char* learnedDomainLabel(int domain);
