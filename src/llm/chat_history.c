// Module includes
#include "chat_history.h"

// Core includes
#include <stddef.h>
#include <stdio.h>
#include <string.h>

static ChatMessage messages[MAX_CHAT_MESSAGES];
static int messageCount = 0;
static unsigned int historyEpoch = 0;

void initChatHistory(void)
{
    messageCount = 0;
    historyEpoch++;
}

void addChatMessage(ChatRole role, const char* text)
{
    if (messageCount >= MAX_CHAT_MESSAGES) return; // TODO: evict oldest once history overflows

    messages[messageCount].role = role;
    memset(&messages[messageCount].info, 0, sizeof(ReplyInfo));
    messages[messageCount].info.source = REPLY_NONE;
    messages[messageCount].info.domain = -1;
    messages[messageCount].info.knowledgeId = -1;
    messages[messageCount].info.quality = -1.0f;
    messages[messageCount].feedback = 0;

    int n = 0;
    while (text[n] != '\0' && n < MAX_MESSAGE_LENGTH - 1)
    {
        messages[messageCount].text[n] = text[n];
        n++;
    }
    messages[messageCount].text[n] = '\0';

    messageCount++;
}

void addAssistantReply(const char* text, const ReplyInfo* info)
{
    if (messageCount >= MAX_CHAT_MESSAGES) return;
    addChatMessage(ROLE_ASSISTANT, text);
    if (info != NULL) messages[messageCount - 1].info = *info;
}

void setChatMessageFeedback(int index, int feedback)
{
    if (index < 0 || index >= messageCount) return;
    messages[index].feedback = feedback;
}

int getChatMessageCount(void)
{
    return messageCount;
}

const ChatMessage* getChatMessage(int index)
{
    if (index < 0 || index >= messageCount) return NULL;
    return &messages[index];
}

void clearChatHistory(void)
{
    messageCount = 0;
    historyEpoch++;
}

unsigned int getChatHistoryEpoch(void)
{
    return historyEpoch;
}

bool saveChatHistoryToFile(const char* path)
{
    FILE* f = fopen(path, "w");
    if (!f) return false;

    for (int i = 0; i < messageCount; i++)
    {
        const char* roleLabel = (messages[i].role == ROLE_USER) ? "User" : "Assistant";
        if (messages[i].role == ROLE_ASSISTANT && messages[i].info.source != REPLY_NONE)
            fprintf(f, "%s (%s):\n%s\n\n", roleLabel, replySourceLabel(messages[i].info.source), messages[i].text);
        else
            fprintf(f, "%s:\n%s\n\n", roleLabel, messages[i].text);
    }

    fclose(f);
    return true;
}