// Module includes
#include "text_to_phonemes.h"

// Core includes
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ===========================================================================
// Phoneme names
// ===========================================================================
// The dictionary below is written in the usual two-letter phoneme names
// so it can be read and edited by hand.

typedef struct { const char* name; Phoneme phoneme; } PhonemeName;

static const PhonemeName phonemeNames[] = {
    { "IY", PH_IY }, { "IH", PH_IH }, { "EH", PH_EH }, { "AE", PH_AE },
    { "AA", PH_AA }, { "AO", PH_AO }, { "UH", PH_UH }, { "UW", PH_UW },
    { "AH", PH_AH }, { "AX", PH_AX }, { "ER", PH_ER },
    { "EY", PH_EY }, { "AY", PH_AY }, { "OY", PH_OY }, { "AW", PH_AW }, { "OW", PH_OW },
    { "M", PH_M }, { "N", PH_N }, { "NG", PH_NG },
    { "P", PH_P }, { "B", PH_B }, { "T", PH_T }, { "D", PH_D }, { "K", PH_K }, { "G", PH_G },
    { "CH", PH_CH }, { "JH", PH_JH },
    { "F", PH_F }, { "V", PH_V }, { "TH", PH_TH }, { "DH", PH_DH },
    { "S", PH_S }, { "Z", PH_Z }, { "SH", PH_SH }, { "ZH", PH_ZH }, { "HH", PH_HH },
    { "L", PH_L }, { "R", PH_R }, { "W", PH_W }, { "Y", PH_Y },
};

#define PHONEME_NAME_COUNT (int)(sizeof(phonemeNames) / sizeof(phonemeNames[0]))

static int phonemeFromName(const char* name, int len)
{
    for (int i = 0; i < PHONEME_NAME_COUNT; i++)
    {
        if ((int)strlen(phonemeNames[i].name) == len && strncmp(phonemeNames[i].name, name, (size_t)len) == 0)
            return (int)phonemeNames[i].phoneme;
    }
    return -1;
}

// ===========================================================================
// Output buffer
// ===========================================================================

typedef struct
{
    SpeechUnit* units;
    int count;
    int max;
} Output;

static void emit(Output* out, int phoneme, unsigned char stress)
{
    if (phoneme < 0 || phoneme >= PHONEME_COUNT) return;
    if (out->count >= out->max) return;
    out->units[out->count].phoneme = (unsigned char)phoneme;
    out->units[out->count].stress = stress;
    out->count++;
}

// Adds the sounds written as names in `spec` ("DH AX"), all at one
// stress. A name may carry a "1" ("P R OW1 T AA N"), which pins the
// stress to that vowel: the guesses further down get some words wrong,
// and this is how the dictionary overrules them. `marked`, when given,
// is set if the spec pinned the stress.
static int emitSpec(Output* out, const char* spec, unsigned char stress, bool* marked)
{
    int added = 0;
    const char* p = spec;
    while (*p)
    {
        while (*p == ' ') p++;
        const char* start = p;
        while (*p && *p != ' ') p++;
        int nameLen = (int)(p - start);
        if (nameLen <= 0) continue;

        unsigned char thisStress = stress;
        if (start[nameLen - 1] == '1')
        {
            nameLen--;
            thisStress = STRESS_PRIMARY;
            if (marked != NULL) *marked = true;
        }
        int id = phonemeFromName(start, nameLen);
        if (id >= 0) { emit(out, id, thisStress); added++; }
    }
    return added;
}

// ===========================================================================
// Dictionary
// ===========================================================================
// Words English spelling gets wrong, the most common function words
// (marked reduced, because that is how they are really said), and the
// terms Sayla uses most often. Everything else goes through the rules.

typedef struct
{
    const char* word;
    const char* sounds;
    unsigned char stress; // STRESS_REDUCED for function words
} DictEntry;

static const DictEntry dictionary[] = {
    // ---- function words: said quickly, with a reduced vowel ----------
    { "a", "AX", STRESS_REDUCED },            { "an", "AX N", STRESS_REDUCED },
    { "the", "DH AX", STRESS_REDUCED },       { "and", "AE N D", STRESS_REDUCED },
    { "of", "AH V", STRESS_REDUCED },         { "to", "T UW", STRESS_REDUCED },
    { "in", "IH N", STRESS_REDUCED },         { "is", "IH Z", STRESS_REDUCED },
    { "it", "IH T", STRESS_REDUCED },         { "its", "IH T S", STRESS_REDUCED },
    { "for", "F AO R", STRESS_REDUCED },      { "on", "AA N", STRESS_REDUCED },
    { "as", "AE Z", STRESS_REDUCED },         { "at", "AE T", STRESS_REDUCED },
    { "by", "B AY", STRESS_REDUCED },         { "or", "AO R", STRESS_REDUCED },
    { "are", "AA R", STRESS_REDUCED },        { "was", "W AH Z", STRESS_REDUCED },
    { "were", "W ER", STRESS_REDUCED },       { "be", "B IY", STRESS_REDUCED },
    { "been", "B IH N", STRESS_REDUCED },     { "from", "F R AH M", STRESS_REDUCED },
    { "that", "DH AE T", STRESS_REDUCED },    { "this", "DH IH S", STRESS_REDUCED },
    { "these", "DH IY Z", STRESS_NORMAL },    { "those", "DH OW Z", STRESS_NORMAL },
    { "them", "DH EH M", STRESS_REDUCED },    { "then", "DH EH N", STRESS_NORMAL },
    { "than", "DH AE N", STRESS_REDUCED },    { "there", "DH EH R", STRESS_NORMAL },
    { "their", "DH EH R", STRESS_REDUCED },   { "they", "DH EY", STRESS_REDUCED },
    { "with", "W IH DH", STRESS_REDUCED },    { "you", "Y UW", STRESS_REDUCED },
    { "your", "Y AO R", STRESS_REDUCED },     { "i", "AY", STRESS_NORMAL },
    { "me", "M IY", STRESS_NORMAL },          { "my", "M AY", STRESS_NORMAL },
    { "we", "W IY", STRESS_REDUCED },         { "he", "HH IY", STRESS_REDUCED },
    { "she", "SH IY", STRESS_NORMAL },        { "him", "HH IH M", STRESS_REDUCED },
    { "her", "HH ER", STRESS_REDUCED },       { "his", "HH IH Z", STRESS_REDUCED },
    { "do", "D UW", STRESS_NORMAL },          { "does", "D AH Z", STRESS_NORMAL },
    { "done", "D AH N", STRESS_NORMAL },      { "doesn", "D AH Z AX N", STRESS_NORMAL },
    { "don", "D OW N", STRESS_NORMAL },       { "doing", "D UW IH NG", STRESS_NORMAL },
    { "have", "HH AE V", STRESS_REDUCED },    { "has", "HH AE Z", STRESS_REDUCED },
    { "had", "HH AE D", STRESS_REDUCED },     { "not", "N AA T", STRESS_NORMAL },
    { "no", "N OW", STRESS_NORMAL },          { "yes", "Y EH S", STRESS_NORMAL },
    { "so", "S OW", STRESS_NORMAL },          { "if", "IH F", STRESS_REDUCED },
    { "but", "B AH T", STRESS_REDUCED },      { "all", "AO L", STRESS_NORMAL },
    { "can", "K AE N", STRESS_REDUCED },      { "will", "W IH L", STRESS_REDUCED },
    { "would", "W UH D", STRESS_NORMAL },     { "could", "K UH D", STRESS_NORMAL },
    { "should", "SH UH D", STRESS_NORMAL },   { "one", "W AH N", STRESS_NORMAL },
    { "two", "T UW", STRESS_NORMAL },         { "once", "W AH N S", STRESS_NORMAL },
    { "what", "W AH T", STRESS_NORMAL },      { "who", "HH UW", STRESS_NORMAL },
    { "why", "W AY", STRESS_NORMAL },         { "how", "HH AW", STRESS_NORMAL },
    { "when", "W EH N", STRESS_NORMAL },      { "where", "W EH R", STRESS_NORMAL },
    { "which", "W IH CH", STRESS_NORMAL },    { "about", "AX B AW T", STRESS_NORMAL },
    { "into", "IH N T UW", STRESS_REDUCED },  { "over", "OW V ER", STRESS_NORMAL },
    { "out", "AW T", STRESS_NORMAL },         { "up", "AH P", STRESS_NORMAL },
    { "use", "Y UW Z", STRESS_NORMAL },       { "used", "Y UW Z D", STRESS_NORMAL },
    { "using", "Y UW Z IH NG", STRESS_NORMAL },

    // ---- irregular spellings -----------------------------------------
    { "said", "S EH D", STRESS_NORMAL },      { "says", "S EH Z", STRESS_NORMAL },
    { "again", "AX G EH N", STRESS_NORMAL },  { "any", "EH N IY", STRESS_NORMAL },
    { "many", "M EH N IY", STRESS_NORMAL },   { "some", "S AH M", STRESS_NORMAL },
    { "come", "K AH M", STRESS_NORMAL },      { "comes", "K AH M Z", STRESS_NORMAL },
    { "give", "G IH V", STRESS_NORMAL },      { "gives", "G IH V Z", STRESS_NORMAL },
    { "get", "G EH T", STRESS_NORMAL },       { "gets", "G EH T S", STRESS_NORMAL },
    { "girl", "G ER L", STRESS_NORMAL },      { "got", "G AA T", STRESS_NORMAL },
    { "go", "G OW", STRESS_NORMAL },          { "goes", "G OW Z", STRESS_NORMAL },
    { "gone", "G AO N", STRESS_NORMAL },      { "live", "L IH V", STRESS_NORMAL },
    { "love", "L AH V", STRESS_NORMAL },      { "move", "M UW V", STRESS_NORMAL },
    { "moves", "M UW V Z", STRESS_NORMAL },   { "here", "HH IH R", STRESS_NORMAL },
    { "work", "W ER K", STRESS_NORMAL },      { "works", "W ER K S", STRESS_NORMAL },
    { "word", "W ER D", STRESS_NORMAL },      { "words", "W ER D Z", STRESS_NORMAL },
    { "world", "W ER L D", STRESS_NORMAL },   { "worth", "W ER TH", STRESS_NORMAL },
    { "walk", "W AO K", STRESS_NORMAL },      { "talk", "T AO K", STRESS_NORMAL },
    { "half", "HH AE F", STRESS_NORMAL },     { "know", "N OW", STRESS_NORMAL },
    { "known", "N OW N", STRESS_NORMAL },     { "knows", "N OW Z", STRESS_NORMAL },
    { "knew", "N UW", STRESS_NORMAL },        { "put", "P UH T", STRESS_NORMAL },
    { "push", "P UH SH", STRESS_NORMAL },     { "pull", "P UH L", STRESS_NORMAL },
    { "full", "F UH L", STRESS_NORMAL },      { "busy", "B IH Z IY", STRESS_NORMAL },
    { "build", "B IH L D", STRESS_NORMAL },   { "built", "B IH L T", STRESS_NORMAL },
    { "laugh", "L AE F", STRESS_NORMAL },     { "enough", "IH N AH F", STRESS_NORMAL },
    { "tough", "T AH F", STRESS_NORMAL },     { "rough", "R AH F", STRESS_NORMAL },
    { "through", "TH R UW", STRESS_NORMAL },  { "though", "DH OW", STRESS_NORMAL },
    { "thought", "TH AO T", STRESS_NORMAL },  { "because", "B IH K AO Z", STRESS_NORMAL },
    { "people", "P IY P AX L", STRESS_NORMAL }, { "machine", "M AX SH IY N", STRESS_NORMAL },
    { "science", "S AY AX N S", STRESS_NORMAL }, { "number", "N AH M B ER", STRESS_NORMAL },
    { "numbers", "N AH M B ER Z", STRESS_NORMAL }, { "answer", "AE N S ER", STRESS_NORMAL },
    { "question", "K W EH S CH AX N", STRESS_NORMAL }, { "questions", "K W EH S CH AX N Z", STRESS_NORMAL },
    { "learn", "L ER N", STRESS_NORMAL },     { "earth", "ER TH", STRESS_NORMAL },
    { "heart", "HH AA R T", STRESS_NORMAL },  { "great", "G R EY T", STRESS_NORMAL },
    { "break", "B R EY K", STRESS_NORMAL },   { "area", "EH R IY AX", STRESS_NORMAL },
    { "idea", "AY D IY AX", STRESS_NORMAL },  { "eye", "AY", STRESS_NORMAL },
    { "water", "W AO T ER", STRESS_NORMAL },  { "want", "W AA N T", STRESS_NORMAL },
    { "wants", "W AA N T S", STRESS_NORMAL }, { "warm", "W AO R M", STRESS_NORMAL },
    { "war", "W AO R", STRESS_NORMAL },       { "toward", "T AO R D", STRESS_NORMAL },
    { "sure", "SH UH R", STRESS_NORMAL },     { "whole", "HH OW L", STRESS_NORMAL },
    { "hour", "AW ER", STRESS_NORMAL },       { "hours", "AW ER Z", STRESS_NORMAL },
    { "our", "AW ER", STRESS_NORMAL },        { "very", "V EH R IY", STRESS_NORMAL },
    { "every", "EH V R IY", STRESS_NORMAL },  { "other", "AH DH ER", STRESS_NORMAL },
    { "another", "AX N AH DH ER", STRESS_NORMAL }, { "mother", "M AH DH ER", STRESS_NORMAL },
    { "together", "T AX G EH DH ER", STRESS_NORMAL }, { "whether", "W EH DH ER", STRESS_NORMAL },
    { "either", "IY DH ER", STRESS_NORMAL },  { "rather", "R AE DH ER", STRESS_NORMAL },
    { "front", "F R AH N T", STRESS_NORMAL }, { "friend", "F R EH N D", STRESS_NORMAL },
    { "first", "F ER S T", STRESS_NORMAL },   { "second", "S EH K AX N D", STRESS_NORMAL },
    { "seconds", "S EH K AX N D Z", STRESS_NORMAL }, { "minute", "M IH N AX T", STRESS_NORMAL },
    { "sign", "S AY N", STRESS_NORMAL },      { "island", "AY L AX N D", STRESS_NORMAL },
    { "listen", "L IH S AX N", STRESS_NORMAL }, { "often", "AO F AX N", STRESS_NORMAL },
    { "only", "OW N L IY", STRESS_NORMAL },   { "also", "AO L S OW", STRESS_NORMAL },
    { "always", "AO L W EY Z", STRESS_NORMAL }, { "usually", "Y UW ZH AX L IY", STRESS_NORMAL },
    { "example", "IH G Z AE M P AX L", STRESS_NORMAL },
    { "examples", "IH G Z AE M P AX L Z", STRESS_NORMAL },
    { "exact", "IH G Z AE K T", STRESS_NORMAL }, { "exactly", "IH G Z AE K T L IY", STRESS_NORMAL },

    // ---- numbers, which are said constantly ---------------------------
    { "hundred", "HH AH N D R AX D", STRESS_NORMAL },
    { "thousand", "TH AW Z AX N D", STRESS_NORMAL },
    { "million", "M IH L Y AX N", STRESS_NORMAL },
    { "billion", "B IH L Y AX N", STRESS_NORMAL },
    { "trillion", "T R IH L Y AX N", STRESS_NORMAL },
    { "zero", "Z IH R OW", STRESS_NORMAL },   { "one", "W AH N", STRESS_NORMAL },
    { "four", "F AO R", STRESS_NORMAL },      { "eight", "EY T", STRESS_NORMAL },
    { "nine", "N AY N", STRESS_NORMAL },      { "twelve", "T W EH L V", STRESS_NORMAL },
    { "twenty", "T W EH N T IY", STRESS_NORMAL }, { "thirty", "TH ER T IY", STRESS_NORMAL },
    { "forty", "F AO R T IY", STRESS_NORMAL },

    // ---- words where "e" is long and the rules would say "eh" --------
    { "meter", "M IY T ER", STRESS_NORMAL },  { "meters", "M IY T ER Z", STRESS_NORMAL },
    { "metre", "M IY T ER", STRESS_NORMAL },  { "metres", "M IY T ER Z", STRESS_NORMAL },
    { "even", "IY V AX N", STRESS_NORMAL },   { "evenly", "IY V AX N L IY", STRESS_NORMAL },
    { "equal", "IY K W AX L", STRESS_NORMAL },
    { "equally", "IY K W AX L IY", STRESS_NORMAL },
    { "region", "R IY JH AX N", STRESS_NORMAL },
    { "period", "P IH R IY AX D", STRESS_NORMAL },
    { "secret", "S IY K R AX T", STRESS_NORMAL },
    { "legal", "L IY G AX L", STRESS_NORMAL },
    { "hero", "HH IH R OW", STRESS_NORMAL },
    { "recent", "R IY S AX N T", STRESS_NORMAL },
    { "series", "S IH R IY Z", STRESS_NORMAL },
    { "medium", "M IY D IY AX M", STRESS_NORMAL },
    { "detail", "D IY T EY L", STRESS_NORMAL },

    // ---- "g" that stays hard in front of e or i -----------------------
    { "begin", "B IH G IH N", STRESS_NORMAL },
    { "begins", "B IH G IH N Z", STRESS_NORMAL },
    { "beginning", "B IH G IH N IH NG", STRESS_NORMAL },
    { "gift", "G IH F T", STRESS_NORMAL },    { "gear", "G IH R", STRESS_NORMAL },
    { "forget", "F ER G EH T", STRESS_NORMAL }, { "target", "T AA R G AX T", STRESS_NORMAL },
    { "geometry", "JH IY AA M AX T R IY", STRESS_NORMAL },

    // ---- other words the rules get wrong ------------------------------
    { "hello", "HH EH L OW", STRESS_NORMAL },
    { "before", "B IH F AO R", STRESS_NORMAL },
    { "between", "B IH T W IY N", STRESS_NORMAL },
    { "several", "S EH V R AX L", STRESS_NORMAL },
    { "general", "JH EH N ER AX L", STRESS_NORMAL },
    { "numeral", "N UW M ER AX L", STRESS_NORMAL },
    { "opinion", "AX P IH N Y AX N", STRESS_NORMAL },
    { "onion", "AH N Y AX N", STRESS_NORMAL },
    { "union", "Y UW N Y AX N", STRESS_NORMAL },
    { "lion", "L AY AX N", STRESS_NORMAL },
    { "travel", "T R AE V AX L", STRESS_NORMAL },
    { "travels", "T R AE V AX L Z", STRESS_NORMAL },
    { "represent", "R EH P R IH Z EH N T", STRESS_NORMAL },
    { "represents", "R EH P R IH Z EH N T S", STRESS_NORMAL },
    { "density", "D EH N S IH T IY", STRESS_NORMAL },
    { "part", "P AA R T", STRESS_NORMAL },
    { "whole", "HH OW L", STRESS_NORMAL },
    { "boil", "B OY L", STRESS_NORMAL },
    { "measure", "M EH ZH ER", STRESS_NORMAL },
    { "average", "AE V R IH JH", STRESS_NORMAL },
    { "temperature", "T EH M P ER AX CH ER", STRESS_NORMAL },
    { "input", "IH1 N P UH T", STRESS_NORMAL },
    { "output", "AW1 T P UH T", STRESS_NORMAL },
    { "month", "M AH N TH", STRESS_NORMAL },
    { "around", "AX R AW N D", STRESS_NORMAL },
    { "atom", "AE T AX M", STRESS_NORMAL },
    { "moon", "M UW N", STRESS_NORMAL },
    { "being", "B IY IH NG", STRESS_NORMAL },
    { "solution", "S AX L UW SH AX N", STRESS_NORMAL },
    { "constant", "K AA N S T AX N T", STRESS_NORMAL },
    { "object", "AA B JH EH K T", STRESS_NORMAL },
    { "center", "S EH N T ER", STRESS_NORMAL },
    { "particle", "P AA R T IH K AX L", STRESS_NORMAL },
    { "electron", "IH L EH K T R AA N", STRESS_NORMAL },
    { "proton", "P R OW1 T AA N", STRESS_NORMAL },
    { "neutron", "N UW1 T R AA N", STRESS_NORMAL },
    { "simpler", "S IH M P L ER", STRESS_NORMAL },
    { "slowly", "S L OW L IY", STRESS_NORMAL },
    { "straight", "S T R EY T", STRESS_NORMAL },
    { "eighty", "EY T IY", STRESS_NORMAL },
    { "sixteen", "S IH K S T IY N", STRESS_NORMAL },
    { "root", "R UW T", STRESS_NORMAL },
    { "factor", "F AE K T ER", STRESS_NORMAL },
    { "created", "K R IY EY T IH D", STRESS_NORMAL },
    { "destroyed", "D IH S T R OY D", STRESS_NORMAL },
    { "does", "D AH Z", STRESS_NORMAL },

    // ---- what Sayla talks about --------------------------------------
    { "sayla", "S EY L AX", STRESS_NORMAL },
    { "physics", "F IH Z IH K S", STRESS_NORMAL },
    { "math", "M AE TH", STRESS_NORMAL },
    { "mathematics", "M AE TH AX M AE T IH K S", STRESS_NORMAL },
    { "python", "P AY TH AA N", STRESS_NORMAL },
    { "code", "K OW D", STRESS_NORMAL },      { "coding", "K OW D IH NG", STRESS_NORMAL },
    { "computer", "K AX M P Y UW T ER", STRESS_NORMAL },
    { "memory", "M EH M ER IY", STRESS_NORMAL },
    { "value", "V AE L Y UW", STRESS_NORMAL }, { "values", "V AE L Y UW Z", STRESS_NORMAL },
    { "variable", "V EH R IY AX B AX L", STRESS_NORMAL },
    { "variables", "V EH R IY AX B AX L Z", STRESS_NORMAL },
    { "function", "F AH NG K SH AX N", STRESS_NORMAL },
    { "functions", "F AH NG K SH AX N Z", STRESS_NORMAL },
    { "pointer", "P OY N T ER", STRESS_NORMAL },
    { "integer", "IH1 N T AX JH ER", STRESS_NORMAL },
    { "array", "AX R EY", STRESS_NORMAL },    { "arrays", "AX R EY Z", STRESS_NORMAL },
    { "algorithm", "AE L G AX R IH DH AX M", STRESS_NORMAL },
    { "energy", "EH N ER JH IY", STRESS_NORMAL },
    { "velocity", "V AX L AA S IH T IY", STRESS_NORMAL },
    { "gravity", "G R AE V IH T IY", STRESS_NORMAL },
    { "acceleration", "AE K S EH L ER EY SH AX N", STRESS_NORMAL },
    { "equation", "IH K W EY ZH AX N", STRESS_NORMAL },
    { "equations", "IH K W EY ZH AX N Z", STRESS_NORMAL },
    { "equals", "IY K W AX L Z", STRESS_NORMAL },
    { "radius", "R EY D IY AX S", STRESS_NORMAL },
    { "circle", "S ER K AX L", STRESS_NORMAL },
    { "square", "S K W EH R", STRESS_NORMAL }, { "squared", "S K W EH R D", STRESS_NORMAL },
    { "triangle", "T R AY AE NG G AX L", STRESS_NORMAL },
    { "angle", "AE NG G AX L", STRESS_NORMAL },
    { "pi", "P AY", STRESS_NORMAL },
    { "derivative", "D IH R IH V AX T IH V", STRESS_NORMAL },
    { "integral", "IH N T AX G R AX L", STRESS_NORMAL },
    { "prime", "P R AY M", STRESS_NORMAL },
    { "divide", "D IH V AY D", STRESS_NORMAL },
    { "divided", "D IH V AY D IH D", STRESS_NORMAL },
    { "fraction", "F R AE K SH AX N", STRESS_NORMAL },
    { "fractions", "F R AE K SH AX N Z", STRESS_NORMAL },
    { "celsius", "S EH L S IY AX S", STRESS_NORMAL },
    { "degrees", "D IH G R IY Z", STRESS_NORMAL },
    { "degree", "D IH G R IY", STRESS_NORMAL },
    { "model", "M AA D AX L", STRESS_NORMAL },
    { "language", "L AE NG G W IH JH", STRESS_NORMAL },
    { "sine", "S AY N", STRESS_NORMAL },      { "cosine", "K OW S AY N", STRESS_NORMAL },
    { "tangent", "T AE N JH AX N T", STRESS_NORMAL },
    { "matrix", "M EY T R IH K S", STRESS_NORMAL },
    { "vector", "V EH K T ER", STRESS_NORMAL },
    { "light", "L AY T", STRESS_NORMAL },
    { "force", "F AO R S", STRESS_NORMAL },
    { "mass", "M AE S", STRESS_NORMAL },
    { "times", "T AY M Z", STRESS_NORMAL },
    { "position", "P AX Z IH SH AX N", STRESS_NORMAL },
    { "change", "CH EY N JH", STRESS_NORMAL },
    { "rate", "R EY T", STRESS_NORMAL },
    { "hello", "HH AX L OW", STRESS_NORMAL },
    { "hi", "HH AY", STRESS_NORMAL },
    { "okay", "OW K EY", STRESS_NORMAL },
    { "thanks", "TH AE NG K S", STRESS_NORMAL },
    { "thank", "TH AE NG K", STRESS_NORMAL },
    { "sorry", "S AA R IY", STRESS_NORMAL },
};

#define DICT_COUNT (int)(sizeof(dictionary) / sizeof(dictionary[0]))

static const DictEntry* lookupWord(const char* word)
{
    for (int i = 0; i < DICT_COUNT; i++)
        if (strcmp(dictionary[i].word, word) == 0) return &dictionary[i];
    return NULL;
}

// ===========================================================================
// Spelling-to-sound rules
// ===========================================================================
//
// A rule is: with this to the left, these letters, and this to the
// right, say these sounds. Rules are tried in order, so the specific
// ones come before the general ones.
//
// In the context patterns:
//   #  one or more vowels        ^  exactly one consonant
//   +  a front vowel (e, i, y)   :  zero or more consonants
//   $  the end of the word       !  the start of the word
//   .  a voiced consonant
// Letters match themselves.

typedef struct
{
    const char* left;
    const char* match;
    const char* right;
    const char* sounds;
} Rule;

static bool isVowelLetter(char c) { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y'; }
static bool isFrontVowel(char c)  { return c == 'e' || c == 'i' || c == 'y'; }
static bool isVoicedLetter(char c)
{
    return strchr("bdgjlmnrvwz", c) != NULL;
}

// Matches `pattern` against the word to the right of `pos`.
static bool matchRight(const char* pattern, const char* word, int len, int pos)
{
    int w = pos;
    for (const char* p = pattern; *p; p++)
    {
        switch (*p)
        {
            case '#':
                if (w >= len || !isVowelLetter(word[w])) return false;
                while (w < len && isVowelLetter(word[w])) w++;
                break;
            case '^':
                if (w >= len || isVowelLetter(word[w])) return false;
                w++;
                break;
            case '+':
                if (w >= len || !isFrontVowel(word[w])) return false;
                w++;
                break;
            case ':':
                while (w < len && !isVowelLetter(word[w])) w++;
                break;
            case '.':
                if (w >= len || !isVoicedLetter(word[w])) return false;
                w++;
                break;
            case '$':
                if (w != len) return false;
                break;
            default:
                if (w >= len || word[w] != *p) return false;
                w++;
                break;
        }
    }
    return true;
}

// Matches `pattern` against the word to the left of `pos`. The pattern
// reads left to right, as it appears in the word.
static bool matchLeft(const char* pattern, const char* word, int pos)
{
    int plen = (int)strlen(pattern);
    int w = pos - 1;
    for (int i = plen - 1; i >= 0; i--)
    {
        char p = pattern[i];
        switch (p)
        {
            case '#':
                if (w < 0 || !isVowelLetter(word[w])) return false;
                while (w >= 0 && isVowelLetter(word[w])) w--;
                break;
            case '^':
                if (w < 0 || isVowelLetter(word[w])) return false;
                w--;
                break;
            case '+':
                if (w < 0 || !isFrontVowel(word[w])) return false;
                w--;
                break;
            case ':':
                while (w >= 0 && !isVowelLetter(word[w])) w--;
                break;
            case '.':
                if (w < 0 || !isVoicedLetter(word[w])) return false;
                w--;
                break;
            case '!':
                if (w != -1) return false;
                break;
            default:
                if (w < 0 || word[w] != p) return false;
                w--;
                break;
        }
    }
    return true;
}

static const Rule rules[] = {
    // ---- word beginnings with silent letters --------------------------
    { "!", "kn", "",      "N" },
    { "!", "gn", "",      "N" },
    { "!", "wr", "",      "R" },
    { "!", "ps", "",      "S" },
    { "!", "wh", "o",     "HH" },   // who, whose
    { "",  "wh", "",      "W" },
    // An opening "re-" before a consonant and another syllable is the
    // unstressed prefix: return, remove, result. ("red", "rest" have
    // nothing after the consonant, so they keep their "eh".)
    { "!", "re", "^#",    "R IH" },

    // ---- endings -----------------------------------------------------
    { "",  "tion", "",    "SH AX N" },
    { "",  "ssion", "",   "SH AX N" },
    { "",  "sion", "",    "ZH AX N" },
    { "",  "cial", "",    "SH AX L" },
    { "",  "tial", "",    "SH AX L" },
    { "",  "ture", "$",   "CH ER" },
    { "",  "sure", "$",   "ZH ER" },
    { "",  "ough", "t",   "AO" },       // thought, bought
    { "",  "ough", "$",   "AH F" },     // enough (also in the dictionary)
    { "",  "augh", "t",   "AO" },       // caught
    { "",  "eigh", "",    "EY" },       // eight, weigh
    { "",  "igh", "",     "AY" },       // high, light
    { "",  "ing", "$",    "IH NG" },
    // "-ed" is a syllable of its own only after t or d, so those two come
    // first: otherwise "wanted" ends in a bare /t/ and "needed" in /t/.
    { "t", "ed", "$",     "IH D" },     // wanted
    { "d", "ed", "$",     "IH D" },     // needed
    { ".", "ed", "$",     "D" },        // called, moved: after a voiced sound
    { "^", "ed", "$",     "T" },        // walked: after a voiceless one
    { "",  "ed", "$",     "D" },        // freed
    { "s", "es", "$",     "IH Z" },     // classes
    { "x", "es", "$",     "IH Z" },
    { "z", "es", "$",     "IH Z" },
    { "sh", "es", "$",    "IH Z" },
    { "ch", "es", "$",    "IH Z" },
    { "",  "es", "$",     "Z" },        // names
    { "^", "le", "$",     "AX L" },     // little, table
    { "",  "ble", "$",    "B AX L" },
    { "",  "ally", "$",   "AX L IY" },
    { "",  "ly", "$",     "L IY" },
    { "",  "ous", "$",    "AX S" },
    { "",  "ful", "$",    "F AX L" },
    { "",  "ment", "$",   "M AX N T" },
    { "",  "ness", "$",   "N AX S" },
    { "",  "able", "$",   "AX B AX L" },
    { "",  "ible", "$",   "AX B AX L" },
    { "",  "ance", "$",   "AX N S" },   // distance, balance
    { "",  "ence", "$",   "AX N S" },   // sentence, difference
    { "",  "age", "$",    "IH JH" },    // message, average
    { "",  "ure", "$",    "ER" },       // figure, pressure
    // The last syllable of an English word is almost always unstressed,
    // and an unstressed vowel is a schwa. Spelling it out ("gener-AL",
    // "mod-EL", "ev-EN") is one of the things that made whole words
    // unrecognizable.
    { "^", "al", "$",     "AX L" },     // general, normal, equal
    { "^", "el", "$",     "AX L" },     // model, travel, level
    { "^", "en", "$",     "AX N" },     // even, given, often
    { "^", "on", "$",     "AX N" },     // person, reason, carbon
    { "^", "et", "$",     "IH T" },     // planet, market
    // "-ion" after l or n is a single "yun" syllable: million, opinion.
    { "l", "ion", "$",    "Y AX N" },
    { "n", "ion", "$",    "Y AX N" },

    // ---- vowel teams -------------------------------------------------
    { "",  "eau", "",     "OW" },
    { "",  "ee", "",      "IY" },
    // "ear" is matched whole, including the r. Matching just the "ea"
    // and emitting an R left the r itself to be matched again, so
    // "learning" came out with two of them.
    { "",  "ear", "$",    "IH R" },     // hear, near, year
    { "",  "ear", "^",    "ER" },       // learn, earth, search
    { "",  "ear", "",     "IH R" },     // hearing, clearer
    { "",  "ea", "",      "IY" },       // eat, read
    { "",  "ei", "",      "EY" },
    { "",  "ey", "",      "EY" },
    { "",  "ew", "",      "UW" },
    { "",  "oo", "k",     "UH" },       // book, look
    { "",  "oo", "d$",    "UH" },       // good, stood
    { "",  "oo", "",      "UW" },       // food, soon
    { "",  "ou", "ld$",   "UH" },       // would, could
    { "",  "ou", "s$",    "AX" },
    { "",  "ou", "r",     "AO" },       // four, your
    { "",  "ou", "",      "AW" },       // out, house
    { "",  "ow", "$",     "OW" },       // know, slow
    { "",  "ow", "^",     "OW" },       // own, bowl
    { "",  "ow", "",      "AW" },       // down, power
    { "",  "oa", "",      "OW" },
    { "",  "oi", "",      "OY" },
    { "",  "oy", "",      "OY" },
    { "",  "au", "",      "AO" },
    { "",  "aw", "",      "AO" },
    { "",  "air", "",     "EH R" },      // air, chair, fair
    { "",  "ai", "",      "EY" },
    { "",  "ay", "",      "EY" },
    { "",  "ie", "$",     "IY" },       // movie
    { "",  "ie", "",      "IY" },       // field, piece
    { "",  "ui", "",      "UW" },
    { "",  "ue", "",      "UW" },

    // ---- vowels before r ----------------------------------------------
    { "",  "ar", "$",     "AA R" },
    { "",  "ar", "^",     "AA R" },
    { "",  "er", "$",     "ER" },
    { "",  "er", "^",     "ER" },
    { "",  "ir", "",      "ER" },
    { "",  "ur", "",      "ER" },
    // A final "-or" that isn't the whole word is unstressed: "factor",
    // "color", "vector" end in the same sound as "father", not "for".
    { "#:", "or", "$",    "ER" },
    { "",  "or", "$",     "AO R" },
    { "",  "or", "^",     "AO R" },

    // ---- single vowels -------------------------------------------------
    // A vowel followed by one consonant and a silent "e" is long:
    // "make", "time", "note", "cute".
    { "",  "a", "^e$",    "EY" },
    { "",  "a", "ll",     "AO" },
    { "",  "a", "l^",     "AO" },       // also, salt
    { "",  "a", "$",      "AX" },       // sofa, data
    { "",  "a", "",       "AE" },
    { "",  "e", "^e$",    "IY" },       // these, complete
    { "",  "e", "$",      "" },         // silent final e
    { "",  "e", "",       "EH" },
    { "",  "i", "^e$",    "AY" },       // time, nine
    { "",  "i", "nd$",    "AY" },       // find, kind
    { "",  "i", "ld$",    "AY" },       // child, mild
    { "",  "i", "gh",     "AY" },
    { "",  "i", "$",      "AY" },
    { "",  "i", "",       "IH" },
    { "",  "o", "^e$",    "OW" },       // note, home
    { "",  "o", "ld$",    "OW" },       // old, cold
    { "",  "o", "$",      "OW" },       // go, hello
    { "",  "o", "",       "AA" },       // hot, stop
    { "",  "u", "^e$",    "UW" },       // tune, rule
    { "",  "u", "ll",     "UH" },       // full, pull
    { "",  "u", "sh$",    "UH" },       // push
    { "",  "u", "",       "AH" },       // but, cup
    { "!", "y", "",       "Y" },        // yes, you
    { "",  "y", "^e$",    "AY" },       // type, style
    { "!^", "y", "$",     "AY" },       // my, by, shy
    { "!^^", "y", "$",    "AY" },       // try, dry, sky
    { "",  "y", "$",      "IY" },       // happy, very
    { "",  "y", "",       "IH" },       // system

    // ---- consonant teams ----------------------------------------------
    { "",  "sch", "",     "S K" },
    { "",  "tch", "",     "CH" },
    { "",  "dge", "",     "JH" },
    { "",  "ch", "",      "CH" },
    { "",  "sh", "",      "SH" },
    { "",  "ph", "",      "F" },
    { "#", "th", "#",     "DH" },       // other, weather
    { "",  "th", "",      "TH" },
    { "",  "ck", "",      "K" },
    { "",  "qu", "",      "K W" },
    { "",  "ng", "$",     "NG" },
    { "",  "ng", "",      "NG" },
    { "",  "gh", "",      "" },         // silent: light, night
    { "",  "mb", "$",     "M" },        // climb
    { "",  "mn", "$",     "M" },        // column

    // ---- single consonants ---------------------------------------------
    { "",  "c", "+",      "S" },        // city, cell
    { "",  "c", "",       "K" },
    { "",  "g", "+",      "JH" },       // general, giant (get/give are in the dictionary)
    { "",  "g", "",       "G" },
    { "#", "s", "#",      "Z" },        // music, easy
    { ".", "s", "$",      "Z" },        // dogs, is
    { "",  "s", "",       "S" },
    { "",  "x", "",       "K S" },
    { "",  "j", "",       "JH" },
    { "",  "b", "",       "B" },
    { "",  "d", "",       "D" },
    { "",  "f", "",       "F" },
    { "",  "h", "",       "HH" },
    { "",  "k", "",       "K" },
    { "",  "l", "",       "L" },
    { "",  "m", "",       "M" },
    { "",  "n", "",       "N" },
    { "",  "p", "",       "P" },
    { "",  "r", "",       "R" },
    { "",  "t", "",       "T" },
    { "",  "v", "",       "V" },
    { "",  "w", "",       "W" },
    { "",  "z", "",       "Z" },
};

#define RULE_COUNT (int)(sizeof(rules) / sizeof(rules[0]))

// ===========================================================================
// One word
// ===========================================================================

// Where the stress goes.
//
// English stress is not free. A handful of endings fix it outright: the
// syllable before "-tion", two before "-ity". A few prefixes are never
// stressed. And a schwa is never stressed at all, in any word -- that
// last rule alone repaired a lot of words, since putting the stress on
// a schwa lengthens and raises exactly the syllable a listener uses to
// tell one word from another. Anything an ending doesn't decide falls
// back to the first syllable, which is where most English words carry
// it.
static bool endsWith(const char* word, const char* suffix)
{
    size_t wn = strlen(word), sn = strlen(suffix);
    return wn > sn && strcmp(word + wn - sn, suffix) == 0;
}

static int stressedVowelIndex(const SpeechUnit* units, int from, int count, const char* word)
{
    static const char* weakPrefixes[] = {
        "be", "de", "re", "in", "im", "un", "con", "com", "ex", "pre", "pro", "per", "sub", "dis"
    };
    // An ending, and how many vowels back from the end of the word the
    // stress lands: "position" -> 2 back, "velocity" -> 3 back.
    static const struct { const char* ending; int back; } endings[] = {
        { "tion", 2 }, { "sion", 2 }, { "cian", 2 }, { "cial", 2 }, { "tial", 2 },
        { "ity",  3 }, { "ety",  3 }, { "ify",  3 }, { "ogy",  3 }, { "omy",  3 },
        { "ical", 3 }, { "ious", 3 }, { "eous", 3 }, { "itude", 3 },
        { "ic",   2 }, { "ics",  2 },
    };

    int vowels[24];
    int vowelCount = 0;
    for (int i = from; i < count && vowelCount < 24; i++)
        if (phonemeTable[units[i].phoneme].cls == CLS_VOWEL) vowels[vowelCount++] = i;
    if (vowelCount == 0) return -1;

    // "-tion" still decides the stress in "positions", so match the
    // endings against the word with a plural "s" taken off.
    char base[64];
    snprintf(base, sizeof(base), "%s", word);
    size_t baseLen = strlen(base);
    if (baseLen > 4 && base[baseLen - 1] == 's') base[--baseLen] = '\0';

    int pick = 0;
    if (vowelCount > 1)
    {
        bool decided = false;
        for (size_t e = 0; e < sizeof(endings) / sizeof(endings[0]) && !decided; e++)
        {
            if (!endsWith(base, endings[e].ending)) continue;
            int idx = vowelCount - endings[e].back;
            if (idx >= 0) { pick = idx; decided = true; }
        }
        if (!decided)
        {
            for (size_t p = 0; p < sizeof(weakPrefixes) / sizeof(weakPrefixes[0]) && !decided; p++)
            {
                size_t n = strlen(weakPrefixes[p]);
                if (strlen(word) > n + 2 && strncmp(word, weakPrefixes[p], n) == 0)
                {
                    pick = 1;
                    decided = true;
                }
            }
        }
    }

    // A schwa is never the stressed syllable: step outward to the
    // nearest vowel that isn't one.
    if (units[vowels[pick]].phoneme == PH_AX)
    {
        for (int d = 1; d < vowelCount; d++)
        {
            if (pick + d < vowelCount && units[vowels[pick + d]].phoneme != PH_AX) { pick += d; break; }
            if (pick - d >= 0 && units[vowels[pick - d]].phoneme != PH_AX) { pick -= d; break; }
        }
    }
    return vowels[pick];
}

// Runs the spelling-to-sound rules over a word.
static void applyRules(const char* word, Output* out, unsigned char defaultStress)
{
    int len = (int)strlen(word);
    int pos = 0;
    while (pos < len)
    {
        // Doubled consonants are one sound: "little", "running".
        if (pos + 1 < len && word[pos] == word[pos + 1] && !isVowelLetter(word[pos]))
        {
            pos++;
            continue;
        }

        bool matched = false;
        for (int r = 0; r < RULE_COUNT && !matched; r++)
        {
            int mlen = (int)strlen(rules[r].match);
            if (pos + mlen > len) continue;
            if (strncmp(word + pos, rules[r].match, (size_t)mlen) != 0) continue;
            if (rules[r].left[0] && !matchLeft(rules[r].left, word, pos)) continue;
            if (rules[r].right[0] && !matchRight(rules[r].right, word, len, pos + mlen)) continue;

            emitSpec(out, rules[r].sounds, defaultStress, NULL);
            pos += mlen;
            matched = true;
        }
        if (!matched) pos++; // a letter no rule covers: skip it rather than guess
    }
}

// English adds "-s" to an enormous number of words, and the spelling
// rules see the wrong word when it is still attached: "takes" is "take"
// plus /s/, not a word whose "a" sits in front of "kes". Splitting the
// ending off first repairs a whole family of verbs and plurals at once.
// Returns the stem, and the ending when it is a syllable of its own.
static bool splitFinalS(const char* word, char* stem, size_t stemSize, const char** syllable)
{
    int len = (int)strlen(word);
    *syllable = NULL;
    if (len < 4 || (size_t)len >= stemSize) return false;
    if (word[len - 1] != 's') return false;

    char prev = word[len - 2];
    // "class", "plus", "this", "analysis": the s belongs to the word.
    if (prev == 's' || prev == 'u' || prev == 'i') return false;

    // "-ies" is a "y" word wearing a disguise: tries, bodies.
    if (len >= 5 && prev == 'e' && word[len - 3] == 'i')
    {
        memcpy(stem, word, (size_t)(len - 3));
        stem[len - 3] = 'y';
        stem[len - 2] = '\0';
        return true;
    }

    // After a hissing sound the ending is its own syllable: boxes, classes.
    if (len >= 5 && prev == 'e')
    {
        char c = word[len - 3], c2 = word[len - 4];
        if (c == 'x' || c == 'z' || c == 's' || (c == 'h' && (c2 == 'c' || c2 == 's')))
        {
            memcpy(stem, word, (size_t)(len - 2));
            stem[len - 2] = '\0';
            *syllable = "IH Z";
            return true;
        }
    }

    memcpy(stem, word, (size_t)(len - 1));
    stem[len - 1] = '\0';
    return true;
}

static bool isVoicelessPhoneme(int phoneme)
{
    switch (phoneme)
    {
        case PH_P: case PH_T: case PH_K: case PH_F:
        case PH_TH: case PH_S: case PH_SH: case PH_CH:
            return true;
        default:
            return false;
    }
}

// Turns one lowercase word into sounds.
static void speakWord(const char* word, Output* out, unsigned char defaultStress)
{
    int len = (int)strlen(word);
    if (len == 0) return;

    const DictEntry* entry = lookupWord(word);
    int start = out->count;
    bool marked = false;
    if (entry != NULL)
    {
        emitSpec(out, entry->sounds, entry->stress == STRESS_REDUCED ? STRESS_REDUCED : STRESS_NORMAL, &marked);
        if (!marked && entry->stress != STRESS_REDUCED && defaultStress != STRESS_REDUCED)
        {
            int idx = stressedVowelIndex(out->units, start, out->count, word);
            if (idx >= 0) out->units[idx].stress = STRESS_PRIMARY;
        }
        return;
    }

    char stem[64];
    const char* syllable = NULL;
    if (splitFinalS(word, stem, sizeof(stem), &syllable))
    {
        const DictEntry* stemEntry = lookupWord(stem);
        if (stemEntry != NULL) emitSpec(out, stemEntry->sounds, STRESS_NORMAL, &marked);
        else applyRules(stem, out, defaultStress);

        if (syllable != NULL)
        {
            emitSpec(out, syllable, defaultStress, NULL);
        }
        else if (out->count > start)
        {
            // /s/ after a voiceless sound, /z/ after everything else.
            bool voiceless = isVoicelessPhoneme(out->units[out->count - 1].phoneme);
            emit(out, voiceless ? PH_S : PH_Z, defaultStress);
        }
    }
    else
    {
        applyRules(word, out, defaultStress);
    }

    if (!marked && defaultStress != STRESS_REDUCED)
    {
        int idx = stressedVowelIndex(out->units, start, out->count, word);
        if (idx >= 0) out->units[idx].stress = STRESS_PRIMARY;
    }
}

// ===========================================================================
// Numbers, symbols and other things that aren't words
// ===========================================================================

static const char* const digitNames[] = { "zero", "one", "two", "three", "four",
                                          "five", "six", "seven", "eight", "nine" };
static const char* const teenNames[] = { "ten", "eleven", "twelve", "thirteen", "fourteen",
                                         "fifteen", "sixteen", "seventeen", "eighteen", "nineteen" };
static const char* const tensNames[] = { "", "", "twenty", "thirty", "forty", "fifty",
                                         "sixty", "seventy", "eighty", "ninety" };

static const char* const letterNames[] = {
    "ay", "bee", "see", "dee", "ee", "ef", "jee", "aych", "eye", "jay", "kay", "el", "em",
    "en", "oh", "pee", "kyoo", "ar", "es", "tee", "yoo", "vee", "double yoo", "eks", "why", "zee"
};

typedef void (*WordSink)(const char* word, void* context);

static void sayUnderThousand(long n, WordSink sink, void* ctx)
{
    if (n >= 100)
    {
        sink(digitNames[n / 100], ctx);
        sink("hundred", ctx);
        n %= 100;
        if (n == 0) return;
    }
    if (n >= 20)
    {
        sink(tensNames[n / 10], ctx);
        n %= 10;
        if (n == 0) return;
        sink(digitNames[n], ctx);
        return;
    }
    if (n >= 10) { sink(teenNames[n - 10], ctx); return; }
    if (n > 0 || 1) sink(digitNames[n], ctx);
}

static void sayNumber(long n, WordSink sink, void* ctx)
{
    if (n < 0) { sink("minus", ctx); n = -n; }
    if (n == 0) { sink("zero", ctx); return; }

    static const struct { long scale; const char* name; } scales[] = {
        { 1000000000L, "billion" }, { 1000000L, "million" }, { 1000L, "thousand" }
    };
    for (size_t i = 0; i < sizeof(scales) / sizeof(scales[0]); i++)
    {
        if (n >= scales[i].scale)
        {
            sayUnderThousand(n / scales[i].scale, sink, ctx);
            sink(scales[i].name, ctx);
            n %= scales[i].scale;
        }
    }
    if (n > 0) sayUnderThousand(n, sink, ctx);
}

// ===========================================================================
// Reading the text
// ===========================================================================

typedef struct
{
    Output* out;
    bool pendingGap;   // a word boundary is owed before the next word
} Reader;

static void sinkWord(const char* word, void* context);

static void pushWord(Reader* rd, const char* word, unsigned char stress)
{
    if (word[0] == '\0') return;
    if (rd->pendingGap && rd->out->count > 0) emit(rd->out, PH_SILENCE, STRESS_NORMAL);
    speakWord(word, rd->out, stress);
    rd->pendingGap = true;
}

static void sinkWord(const char* word, void* context)
{
    pushWord((Reader*)context, word, STRESS_NORMAL);
}

static void pushPause(Reader* rd, Phoneme pause)
{
    if (rd->out->count == 0) return;
    // Replace a plain word gap with the longer pause.
    if (rd->out->count > 0 && rd->out->units[rd->out->count - 1].phoneme == PH_SILENCE)
        rd->out->count--;
    emit(rd->out, pause, STRESS_NORMAL);
    rd->pendingGap = false;
}

static bool isAcronym(const char* token, int len)
{
    if (len < 2 || len > 6) return false;
    for (int i = 0; i < len; i++)
        if (!isupper((unsigned char)token[i])) return false;
    return true;
}

static void speakLetters(Reader* rd, const char* token, int len)
{
    for (int i = 0; i < len; i++)
    {
        char c = (char)tolower((unsigned char)token[i]);
        if (c >= 'a' && c <= 'z')
        {
            const char* name = letterNames[c - 'a'];
            // "double yoo" is two words.
            char buf[16];
            const char* space = strchr(name, ' ');
            if (space)
            {
                size_t n = (size_t)(space - name);
                memcpy(buf, name, n); buf[n] = '\0';
                pushWord(rd, buf, STRESS_NORMAL);
                pushWord(rd, space + 1, STRESS_NORMAL);
            }
            else
            {
                pushWord(rd, name, STRESS_NORMAL);
            }
        }
        else if (isdigit((unsigned char)c))
        {
            pushWord(rd, digitNames[c - '0'], STRESS_NORMAL);
        }
    }
}

// Splits runTogetherNames and snake_case into separate words.
static void speakIdentifier(Reader* rd, const char* token, int len)
{
    char part[64];
    int p = 0;
    for (int i = 0; i < len; i++)
    {
        char c = token[i];
        bool boundary = (c == '_' || c == '-');
        bool camel = (i > 0 && isupper((unsigned char)c) && islower((unsigned char)token[i - 1]));
        if (boundary || camel)
        {
            if (p > 0) { part[p] = '\0'; pushWord(rd, part, STRESS_NORMAL); p = 0; }
            if (boundary) continue;
        }
        if (p < (int)sizeof(part) - 1 && isalpha((unsigned char)c))
            part[p++] = (char)tolower((unsigned char)c);
    }
    if (p > 0) { part[p] = '\0'; pushWord(rd, part, STRESS_NORMAL); }
}

int textToPhonemes(const char* text, SpeechUnit* outUnits, int maxUnits)
{
    Output out = { outUnits, 0, maxUnits };
    Reader rd = { &out, false };
    if (text == NULL) return 0;

    int len = (int)strlen(text);
    int i = 0;

    while (i < len && out.count < maxUnits - 2)
    {
        unsigned char c = (unsigned char)text[i];

        if (isspace(c)) { i++; continue; }

        // ---- numbers ----------------------------------------------------
        if (isdigit(c))
        {
            long whole = 0;
            int start = i;
            while (i < len && isdigit((unsigned char)text[i]))
            {
                if (whole < 100000000L) whole = whole * 10 + (text[i] - '0');
                i++;
            }
            int digits = i - start;
            if (digits > 9)
            {
                // Too long to say as a number (an id, say): read the digits.
                for (int k = start; k < i; k++) pushWord(&rd, digitNames[text[k] - '0'], STRESS_NORMAL);
            }
            else
            {
                sayNumber(whole, sinkWord, &rd);
            }

            // Decimals: "3.14" -> "three point one four".
            if (i + 1 < len && text[i] == '.' && isdigit((unsigned char)text[i + 1]))
            {
                i++;
                pushWord(&rd, "point", STRESS_NORMAL);
                while (i < len && isdigit((unsigned char)text[i]))
                {
                    pushWord(&rd, digitNames[text[i] - '0'], STRESS_NORMAL);
                    i++;
                }
            }
            continue;
        }

        // ---- words ------------------------------------------------------
        if (isalpha(c))
        {
            int start = i;
            while (i < len && (isalnum((unsigned char)text[i]) || text[i] == '_' ||
                               (text[i] == '\'' && i + 1 < len && isalpha((unsigned char)text[i + 1]))))
                i++;
            int wlen = i - start;
            char token[64];
            if (wlen >= (int)sizeof(token)) wlen = (int)sizeof(token) - 1;
            memcpy(token, text + start, (size_t)wlen);
            token[wlen] = '\0';

            if (wlen == 1)
            {
                // A single letter is a letter name ("x squared", "C") --
                // except "a" and "I", which are words far more often than
                // they are letters. Saying the article "a" as the letter
                // "ay" put a stressed, wrong-sounding syllable into a
                // large share of all sentences.
                char only = (char)tolower((unsigned char)token[0]);
                if (only == 'a' || only == 'i')
                {
                    token[0] = only;
                    const DictEntry* single = lookupWord(token);
                    pushWord(&rd, token, single ? single->stress : STRESS_NORMAL);
                }
                else
                {
                    speakLetters(&rd, token, 1);
                }
                continue;
            }
            if (isAcronym(token, wlen))
            {
                speakLetters(&rd, token, wlen);
                continue;
            }

            // Strip a trailing "'s" and say it as a plural.
            bool possessive = false;
            char* apostrophe = strchr(token, '\'');
            if (apostrophe != NULL)
            {
                if (tolower((unsigned char)apostrophe[1]) == 's' && apostrophe[2] == '\0')
                {
                    *apostrophe = '\0';
                    possessive = true;
                }
                else if (strcmp(apostrophe, "'t") == 0 || strcmp(apostrophe, "'re") == 0 ||
                         strcmp(apostrophe, "'ll") == 0 || strcmp(apostrophe, "'ve") == 0 ||
                         strcmp(apostrophe, "'m") == 0 || strcmp(apostrophe, "'d") == 0)
                {
                    // "don't", "it's": say the two parts.
                    char tail[8];
                    snprintf(tail, sizeof(tail), "%s", apostrophe + 1);
                    *apostrophe = '\0';
                    for (char* q = token; *q; q++) *q = (char)tolower((unsigned char)*q);
                    pushWord(&rd, token, STRESS_NORMAL);
                    if (strcmp(tail, "t") == 0) pushWord(&rd, "not", STRESS_REDUCED);
                    else if (strcmp(tail, "re") == 0) pushWord(&rd, "are", STRESS_REDUCED);
                    else if (strcmp(tail, "ll") == 0) pushWord(&rd, "will", STRESS_REDUCED);
                    else if (strcmp(tail, "ve") == 0) pushWord(&rd, "have", STRESS_REDUCED);
                    else if (strcmp(tail, "m") == 0) pushWord(&rd, "am", STRESS_REDUCED);
                    else if (strcmp(tail, "d") == 0) pushWord(&rd, "would", STRESS_REDUCED);
                    continue;
                }
            }

            bool mixedCase = false;
            for (int k = 1; k < (int)strlen(token); k++)
                if (isupper((unsigned char)token[k])) mixedCase = true;
            bool hasUnderscore = strchr(token, '_') != NULL;

            if (mixedCase || hasUnderscore)
            {
                speakIdentifier(&rd, token, (int)strlen(token));
            }
            else
            {
                for (char* q = token; *q; q++) *q = (char)tolower((unsigned char)*q);
                const DictEntry* entry = lookupWord(token);
                pushWord(&rd, token, entry ? entry->stress : STRESS_NORMAL);
            }
            if (possessive) pushWord(&rd, "s", STRESS_REDUCED);
            continue;
        }

        // ---- punctuation and symbols -------------------------------------
        switch (c)
        {
            case '.':
                // A period inside a word ("e.g.") isn't a sentence end.
                if (i + 1 < len && !isspace((unsigned char)text[i + 1]) && text[i + 1] != '\0' &&
                    isalnum((unsigned char)text[i + 1]))
                    { i++; break; }
                pushPause(&rd, PH_FULLSTOP);
                i++;
                break;
            case '!':
                pushPause(&rd, PH_FULLSTOP);
                i++;
                break;
            case '?':
                pushPause(&rd, PH_QUESTION);
                i++;
                break;
            case ',': case ';': case ':':
                pushPause(&rd, PH_PAUSE);
                i++;
                break;
            case '\n':
                pushPause(&rd, PH_PAUSE);
                i++;
                break;
            case '=': pushWord(&rd, "equals", STRESS_NORMAL); i++; break;
            case '+': pushWord(&rd, "plus", STRESS_NORMAL); i++; break;
            case '*': pushWord(&rd, "times", STRESS_NORMAL); i++; break;
            case '%': pushWord(&rd, "percent", STRESS_NORMAL); i++; break;
            case '&': pushWord(&rd, "and", STRESS_REDUCED); i++; break;
            case '@': pushWord(&rd, "at", STRESS_REDUCED); i++; break;
            case '<': pushWord(&rd, "less", STRESS_NORMAL); pushWord(&rd, "than", STRESS_REDUCED); i++; break;
            case '>': pushWord(&rd, "greater", STRESS_NORMAL); pushWord(&rd, "than", STRESS_REDUCED); i++; break;
            case '^':
                pushWord(&rd, "to", STRESS_REDUCED);
                pushWord(&rd, "the", STRESS_REDUCED);
                pushWord(&rd, "power", STRESS_NORMAL);
                pushWord(&rd, "of", STRESS_REDUCED);
                i++;
                break;
            case '/':
                pushWord(&rd, "over", STRESS_NORMAL);
                i++;
                break;
            case '-':
                // A hyphen between words is just a gap; a minus sign in
                // front of a number is spoken.
                if (i + 1 < len && isdigit((unsigned char)text[i + 1])) pushWord(&rd, "minus", STRESS_NORMAL);
                i++;
                break;
            case '(': case ')': case '[': case ']': case '{': case '}':
            case '"': case '\'': case '`': case '\\': case '|': case '#': case '$': case '~':
                i++;
                break;
            default:
                i++;
                break;
        }
    }

    // End on a full stop, so the pitch falls the way a finished sentence does.
    if (out.count > 0)
    {
        unsigned char last = out.units[out.count - 1].phoneme;
        if (last == PH_SILENCE) out.count--;
        last = out.count > 0 ? out.units[out.count - 1].phoneme : PH_SILENCE;
        if (last != PH_FULLSTOP && last != PH_QUESTION && last != PH_PAUSE)
            emit(&out, PH_FULLSTOP, STRESS_NORMAL);
    }

    return out.count;
}
