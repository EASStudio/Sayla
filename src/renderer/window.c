// Module includes
#include "window.h"
#include "welcome.h"
#include "sidebar.h"
#include "chat_view.h"
#include "thinking.h"
#include "live_view.h"
#include "../llm/input.h"
#include "../llm/chat_history.h"
#include "../llm/engine.h"
#include "../vad/voice.h"
#include "colors.h"

// Core includes
#include <stdio.h>
#include <string.h>

// A strip across the top of the content area while models train or
// fine-tune. Sayla stays usable meanwhile: answers come from the knowledge
// base and tools until each domain's model is ready.
static void drawTrainingBanner(Rectangle area, const TrainingProgress* progress)
{
    DrawRectangleRec(area, COLOR_BANNER_BG);
    DrawLine((int)area.x, (int)(area.y + area.height - 1), (int)(area.x + area.width), (int)(area.y + area.height - 1), COLOR_BOX_BORDER);

    const ModelConfig* model = getModelConfigAt(getActiveModelIndex());
    char eta[48] = "";
    if (progress->secondsRemaining >= 0.0)
    {
        long secs = (long)progress->secondsRemaining;
        if (secs >= 3600) snprintf(eta, sizeof(eta), ", about %ld h %02ld min left", secs / 3600, (secs % 3600) / 60);
        else if (secs >= 60) snprintf(eta, sizeof(eta), ", about %ld min left", secs / 60);
        else snprintf(eta, sizeof(eta), ", under a minute left");
    }

    char label[256];
    if (progress->isDone)
        snprintf(label, sizeof(label), "Learning from your feedback: %s%s", progress->domainName, eta);
    else if (progress->isTraining)
        snprintf(label, sizeof(label), "Training %s: %s (loss %.2f)%s -- answering from memory until it's done",
                 model->name, progress->domainName, progress->lastLoss, eta);
    else
        snprintf(label, sizeof(label), "Loading %s...", model->name);

    int fontSize = 14;
    // Shorten to fit.
    int len = (int)strlen(label);
    while (len > 8 && MeasureText(label, fontSize) > (int)area.width - 24)
    {
        label[--len] = '\0';
        memcpy(label + len - 3, "...", 3);
    }
    DrawText(label, (int)(area.x + 12), (int)(area.y + 6), fontSize, COLOR_SIDEBAR_TEXT);

    if (progress->totalSteps > 0)
    {
        float fraction = (float)progress->step / (float)progress->totalSteps;
        if (fraction > 1.0f) fraction = 1.0f;
        DrawRectangle((int)area.x, (int)(area.y + area.height - 4), (int)(area.width * fraction), 3, COLOR_SEND_ON);
    }
}

void createWindow()
{
    SetConfigFlags(FLAG_WINDOW_RESIZABLE);
    SetConfigFlags(FLAG_MSAA_4X_HINT);
    SetConfigFlags(FLAG_WINDOW_HIGHDPI);

    InitWindow(INITIAL_WIDTH, INITIAL_HEIGHT, TITLE);
    SetWindowMinSize(MIN_WIDTH, MIN_HEIGHT);

    SetTargetFPS(60);

    InitAudioDevice();

    initChatHistory();

    initVoice(WHISPER_MODEL_PATH);

    startEngineInitAsync();

    while (!WindowShouldClose())
    {
        int screenWidth  = GetScreenWidth();
        int screenHeight = GetScreenHeight();

        TrainingProgress progress = getTrainingProgress();

        updateVoice();
        updateEngine();

        BeginDrawing();
        ClearBackground(RAYWHITE);

        if (!progress.knowledgeReady)
        {
            Rectangle fullScreen = { 0, 0, (float)screenWidth, (float)screenHeight };
            drawCenteredThinkingScreen(fullScreen, "Loading Sayla's knowledge...");
            EndDrawing();
            continue;
        }

        bool showBanner = !progress.isDone || progress.isTraining;
        float bannerHeight = showBanner ? TRAINING_BANNER_HEIGHT : 0.0f;

        Rectangle contentArea =
        {
            SIDEBAR_WIDTH,
            bannerHeight,
            (float)screenWidth - SIDEBAR_WIDTH,
            (float)screenHeight - bannerHeight
        };

        // Ctrl+S to save
        bool ctrlHeld = IsKeyDown(KEY_LEFT_CONTROL) || IsKeyDown(KEY_RIGHT_CONTROL) || IsKeyDown(KEY_LEFT_SUPER)   || IsKeyDown(KEY_RIGHT_SUPER);
        if (ctrlHeld && IsKeyPressed(KEY_S))
        {
            saveChatHistoryToFile(CHAT_HISTORY_SAVE_PATH);
        }

        drawSidebar();

        if (showBanner)
        {
            Rectangle banner = { SIDEBAR_WIDTH, 0, (float)screenWidth - SIDEBAR_WIDTH, bannerHeight };
            drawTrainingBanner(banner, &progress);
        }

        if (getSidebarPanelMode() == PANEL_LIVE)
        {
            drawLivePanel(contentArea);
        }
        else
        {
            if (getChatMessageCount() == 0 && !isThinking())
            {
                drawWelcomeBar(contentArea);
            }
            else
            {
                drawChatView(contentArea);
            }

            drawInputBox(contentArea);
        }

        EndDrawing();
    }

    freeVoice();
    freeEngine();
    CloseAudioDevice();
    CloseWindow();
}