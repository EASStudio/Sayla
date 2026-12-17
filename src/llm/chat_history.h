#pragma once

#include "engine.h" // ReplyInfo

#include <stdbool.h>

#define MAX_CHAT_MESSAGES 500
#define MAX_MESSAGE_LENGTH 4000

typedef enum
{
    ROLE_USER,
    ROLE_ASSISTANT
} ChatRole;

typedef struct
{
    ChatRole role;
    char text[MAX_MESSAGE_LENGTH];
    ReplyInfo info;   // where an assistant reply came from (source REPLY_NONE for user messages)
    int feedback;     // +1 Good, -1 Wrong, 0 not rated
} ChatMessage;

void initChatHistory(void);
void addChatMessage(ChatRole role, const char* text);
void addAssistantReply(const char* text, const ReplyInfo* info);
void setChatMessageFeedback(int index, int feedback);
int getChatMessageCount(void);
const ChatMessage* getChatMessage(int index);
void clearChatHistory(void);
bool saveChatHistoryToFile(const char* path);

// Increments every time the history is initialized or cleared. Anything
// that caches state derived from the history (conversation memory, the
// Live panel's code split) compares this to know the old state is gone --
// the message count alone can't tell, since a cleared chat can grow back
// to the same count.
unsigned int getChatHistoryEpoch(void);