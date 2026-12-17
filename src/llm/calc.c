// Module includes
#include "calc.h"

// Core includes
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
  #define M_PI 3.14159265358979323846
#endif
#ifndef M_E
  #define M_E 2.71828182845904523536
#endif

// ---- Recursive-descent parser -------------------------------------------------
//
//   expr    := term (('+' | '-') term)*
//   term    := unary (('*' | '/' | '%') unary)*
//   unary   := ('-' | '+') unary | power
//   power   := postfix ('^' unary)?          (right-associative)
//   postfix := primary '!'*
//   primary := number | constant | func '(' expr ')' | func primary | '(' expr ')'

typedef struct
{
    const char* p;
    bool degrees;
    bool error;
} Parser;

static void skipSpaces(Parser* ps)
{
    while (*ps->p == ' ') ps->p++;
}

static double parseExpr(Parser* ps);
static double parseUnary(Parser* ps);

static bool matchWord(Parser* ps, const char* word)
{
    size_t n = strlen(word);
    if (strncmp(ps->p, word, n) != 0) return false;
    if (isalpha((unsigned char)ps->p[n])) return false;
    ps->p += n;
    return true;
}

static double applyFunction(Parser* ps, const char* name, double x)
{
    double angle = ps->degrees ? x * M_PI / 180.0 : x;
    if (strcmp(name, "sqrt") == 0) { if (x < 0) ps->error = true; return sqrt(x); }
    if (strcmp(name, "cbrt") == 0) return cbrt(x);
    if (strcmp(name, "sin") == 0) return sin(angle);
    if (strcmp(name, "cos") == 0) return cos(angle);
    if (strcmp(name, "tan") == 0) return tan(angle);
    if (strcmp(name, "log") == 0) { if (x <= 0) ps->error = true; return log10(x); }
    if (strcmp(name, "ln") == 0) { if (x <= 0) ps->error = true; return log(x); }
    if (strcmp(name, "abs") == 0) return fabs(x);
    if (strcmp(name, "exp") == 0) return exp(x);
    ps->error = true;
    return 0.0;
}

static double parsePrimary(Parser* ps)
{
    skipSpaces(ps);

    if (*ps->p == '(')
    {
        ps->p++;
        double v = parseExpr(ps);
        skipSpaces(ps);
        if (*ps->p != ')') { ps->error = true; return 0.0; }
        ps->p++;
        return v;
    }

    if (isdigit((unsigned char)*ps->p) || (*ps->p == '.' && isdigit((unsigned char)ps->p[1])))
    {
        char* end;
        double v = strtod(ps->p, &end);
        ps->p = end;
        return v;
    }

    static const char* functions[] = { "sqrt", "cbrt", "sin", "cos", "tan", "log", "ln", "abs", "exp" };
    for (size_t i = 0; i < sizeof(functions) / sizeof(functions[0]); i++)
    {
        if (matchWord(ps, functions[i]))
        {
            double arg = parseUnary(ps); // "sqrt 16", "sqrt(16)", "sin -1" all work
            return applyFunction(ps, functions[i], arg);
        }
    }

    if (matchWord(ps, "pi")) return M_PI;
    if (matchWord(ps, "e")) return M_E;

    ps->error = true;
    return 0.0;
}

static double factorial(Parser* ps, double x)
{
    if (x < 0 || x > 170 || floor(x) != x) { ps->error = true; return 0.0; }
    double r = 1.0;
    for (int i = 2; i <= (int)x; i++) r *= i;
    return r;
}

static double parsePostfix(Parser* ps)
{
    double v = parsePrimary(ps);
    skipSpaces(ps);
    while (*ps->p == '!' && ps->p[1] != '=')
    {
        ps->p++;
        v = factorial(ps, v);
        skipSpaces(ps);
    }
    return v;
}

static double parsePower(Parser* ps)
{
    double base = parsePostfix(ps);
    skipSpaces(ps);
    if (*ps->p == '^')
    {
        ps->p++;
        double exponent = parseUnary(ps);
        return pow(base, exponent);
    }
    return base;
}

static double parseUnary(Parser* ps)
{
    skipSpaces(ps);
    if (*ps->p == '-') { ps->p++; return -parseUnary(ps); }
    if (*ps->p == '+') { ps->p++; return parseUnary(ps); }
    return parsePower(ps);
}

static double parseTerm(Parser* ps)
{
    double v = parseUnary(ps);
    for (;;)
    {
        skipSpaces(ps);
        char op = *ps->p;
        if (op != '*' && op != '/' && op != '%') break;
        ps->p++;
        double rhs = parseUnary(ps);
        if (op == '*') v *= rhs;
        else if (op == '/') { if (rhs == 0.0) ps->error = true; else v /= rhs; }
        else { if (rhs == 0.0) ps->error = true; else v = fmod(v, rhs); }
    }
    return v;
}

static double parseExpr(Parser* ps)
{
    double v = parseTerm(ps);
    for (;;)
    {
        skipSpaces(ps);
        char op = *ps->p;
        if (op != '+' && op != '-') break;
        ps->p++;
        double rhs = parseTerm(ps);
        v = (op == '+') ? v + rhs : v - rhs;
    }
    return v;
}

bool evaluateExpression(const char* expression, bool degrees, double* result)
{
    Parser ps = { expression, degrees, false };
    double v = parseExpr(&ps);
    skipSpaces(&ps);
    if (ps.error || *ps.p != '\0' || isnan(v) || isinf(v)) return false;
    *result = v;
    return true;
}

// ---- Turning a question into an expression -------------------------------------

typedef struct
{
    const char* phrase;
    const char* replacement;
} Rewrite;

// Longest phrases first so "divided by" wins over "by", etc.
static const Rewrite REWRITES[] = {
    { "to the power of", " ^ " },
    { "raised to the power of", " ^ " },
    { "raised to", " ^ " },
    { "to the power", " ^ " },
    { "the square root of", " sqrt " },
    { "square root of", " sqrt " },
    { "the cube root of", " cbrt " },
    { "cube root of", " cbrt " },
    { "divided by", " / " },
    { "multiplied by", " * " },
    { "percent of", " %of " },
    { "% of", " %of " },
    { "times", " * " },
    { "plus", " + " },
    { "minus", " - " },
    { "over", " / " },
    { "mod", " % " },
    { "modulo", " % " },
    { "squared", " ^ 2 " },
    { "cubed", " ^ 3 " },
    { "factorial of", " fact " },
    { "factorial", " ! " },
    { "sine of", " sin " },
    { "cosine of", " cos " },
    { "tangent of", " tan " },
    { "sin of", " sin " },
    { "cos of", " cos " },
    { "tan of", " tan " },
    { "log of", " log " },
    { "natural log of", " ln " },
    { "absolute value of", " abs " },
    { "degrees", " " },
    { "degree", " " },
    { "x", " * " },      // only reached between numbers, see below
    { "\xc3\x97", " * " }, // UTF-8 multiplication sign
    { "\xc3\xb7", " / " }, // UTF-8 division sign
};

static const char* FILLER[] = {
    "what", "whats", "what's", "is", "the", "of", "calculate", "compute", "evaluate", "solve",
    "please", "can", "you", "tell", "me", "equal", "equals", "value", "how", "much", "and",
    "result", "answer", "find", "work", "out", "hey", "sayla", "do", "does", "number", "it"
};

static bool isFiller(const char* w, int len)
{
    for (size_t i = 0; i < sizeof(FILLER) / sizeof(FILLER[0]); i++)
        if ((int)strlen(FILLER[i]) == len && strncmp(FILLER[i], w, (size_t)len) == 0) return true;
    return false;
}

static bool isFunctionWord(const char* w, int len)
{
    static const char* words[] = { "sqrt", "cbrt", "sin", "cos", "tan", "log", "ln", "abs", "exp", "pi", "e", "fact" };
    for (size_t i = 0; i < sizeof(words) / sizeof(words[0]); i++)
        if ((int)strlen(words[i]) == len && strncmp(words[i], w, (size_t)len) == 0) return true;
    return false;
}

// Formats with up to 10 significant digits, without trailing zeros.
static void formatNumber(double v, char* out, int outSize)
{
    if (fabs(v - llround(v)) < 1e-9 && fabs(v) < 1e15)
    {
        snprintf(out, (size_t)outSize, "%lld", (long long)llround(v));
        return;
    }
    snprintf(out, (size_t)outSize, "%.10g", v);
}

bool tryCalculate(const char* question, char* out, int outSize)
{
    char lower[512];
    int n = 0;
    for (const char* p = question; *p && n < (int)sizeof(lower) - 1; p++)
        lower[n++] = (char)tolower((unsigned char)*p);
    lower[n] = '\0';

    bool degrees = strstr(lower, "degree") != NULL;

    // Apply phrase rewrites. "x" only means multiply between two numbers.
    char rewritten[1024];
    int o = 0;
    for (int i = 0; lower[i] && o < (int)sizeof(rewritten) - 16; )
    {
        bool replaced = false;
        for (size_t r = 0; r < sizeof(REWRITES) / sizeof(REWRITES[0]); r++)
        {
            size_t len = strlen(REWRITES[r].phrase);
            if (strncmp(lower + i, REWRITES[r].phrase, len) != 0) continue;

            bool isWord = isalpha((unsigned char)REWRITES[r].phrase[0]);
            if (isWord)
            {
                if (i > 0 && isalpha((unsigned char)lower[i - 1])) continue;
                if (isalpha((unsigned char)lower[i + len])) continue;
            }
            if (strcmp(REWRITES[r].phrase, "x") == 0)
            {
                int b = i - 1;
                while (b >= 0 && lower[b] == ' ') b--;
                int f = i + 1;
                while (lower[f] == ' ') f++;
                bool numBefore = b >= 0 && (isdigit((unsigned char)lower[b]) || lower[b] == ')');
                bool numAfter = isdigit((unsigned char)lower[f]) || lower[f] == '(';
                if (!(numBefore && numAfter)) continue;
            }

            const char* rep = REWRITES[r].replacement;
            size_t repLen = strlen(rep);
            if (o + (int)repLen >= (int)sizeof(rewritten) - 1) break;
            memcpy(rewritten + o, rep, repLen);
            o += (int)repLen;
            i += (int)len;
            replaced = true;
            break;
        }
        if (!replaced) rewritten[o++] = lower[i++];
    }
    rewritten[o] = '\0';

    // Keep numbers, operators and function words; drop filler; anything
    // else means this isn't pure arithmetic. `expr` is what gets evaluated,
    // `disp` is how the calculation is shown back ("18% of 250").
    char expr[1024];
    char disp[1024];
    int e = 0;
    int ds = 0;
    int numbers = 0;
    int operators = 0;
    int functions = 0;
    bool pendingPercentOf = false;
    const char* p = rewritten;

    #define EMIT(str, n) do { memcpy(expr + e, (str), (size_t)(n)); e += (n); } while (0)
    #define SHOW(str, n) do { memcpy(disp + ds, (str), (size_t)(n)); ds += (n); } while (0)

    while (*p && e < (int)sizeof(expr) - 32 && ds < (int)sizeof(disp) - 32)
    {
        unsigned char c = (unsigned char)*p;
        if (c == ' ' || c == '?' || c == '=' || c == '\t' || c == '\n' || c == '\r')
        {
            p++;
            continue;
        }
        if (c == ',')
        {
            // Thousands separator between digits ("1,000") vs a list comma.
            if (p > rewritten && isdigit((unsigned char)p[-1]) && isdigit((unsigned char)p[1]) &&
                isdigit((unsigned char)p[2]) && isdigit((unsigned char)p[3]))
            {
                p++;
                continue;
            }
            return false;
        }
        if (isdigit(c) || c == '.')
        {
            const char* start = p;
            while (isdigit((unsigned char)*p) || *p == '.') p++;
            EMIT(start, (int)(p - start));
            SHOW(start, (int)(p - start));
            numbers++;
            if (pendingPercentOf)
            {
                EMIT(")", 1);
                pendingPercentOf = false;
            }
            continue;
        }
        if (c == '%' && strncmp(p, "%of", 3) == 0)
        {
            // "A %of B" -> (A / 100 * (B))
            EMIT("/100*(", 6);
            SHOW("% of ", 5);
            pendingPercentOf = true;
            operators++;
            p += 3;
            continue;
        }
        if (c == '%')
        {
            // A bare trailing "15%" means 0.15.
            const char* ahead = p + 1;
            while (*ahead == ' ' || *ahead == '?') ahead++;
            if (*ahead == '\0' && numbers > 0)
            {
                EMIT("/100", 4);
                SHOW("%", 1);
                operators++;
                p++;
                continue;
            }
        }
        if (strchr("+-*/^%()!", (int)c))
        {
            expr[e++] = (char)c;
            int back = ds - 1;
            while (back >= 0 && disp[back] == ' ') back--;
            bool unary = (c == '-' || c == '+') && (back < 0 || strchr("+-*/^%(", disp[back]) != NULL);
            if (c == '(' || c == ')' || c == '!' || unary) disp[ds++] = (char)c;
            else { disp[ds++] = ' '; disp[ds++] = (char)c; disp[ds++] = ' '; }
            if (c != '(' && c != ')') operators++;
            p++;
            continue;
        }
        if (isalpha(c) || c == '\'')
        {
            const char* start = p;
            while (isalpha((unsigned char)*p) || *p == '\'') p++;
            int len = (int)(p - start);
            if (isFiller(start, len)) continue;
            if (len == 4 && strncmp(start, "fact", 4) == 0)
            {
                // "fact N" -> "(N)!"
                while (*p == ' ') p++;
                if (!isdigit((unsigned char)*p)) return false;
                const char* num = p;
                while (isdigit((unsigned char)*p)) p++;
                EMIT("(", 1);
                EMIT(num, (int)(p - num));
                EMIT(")!", 2);
                SHOW(num, (int)(p - num));
                SHOW("!", 1);
                numbers++;
                functions++;
                continue;
            }
            if (isFunctionWord(start, len))
            {
                EMIT(" ", 1);
                EMIT(start, len);
                EMIT(" ", 1);
                SHOW(start, len);
                SHOW(" ", 1);
                if (!(len == 2 && strncmp(start, "pi", 2) == 0) && !(len == 1 && start[0] == 'e')) functions++;
                else numbers++;
                continue;
            }
            return false; // a word we don't understand: not a pure calculation
        }
        return false; // any other symbol
    }
    #undef EMIT
    #undef SHOW
    if (pendingPercentOf) return false;
    expr[e] = '\0';
    disp[ds] = '\0';

    // Needs something to actually compute: two numbers and an operator, or
    // a function applied to a number.
    if (numbers == 0) return false;
    if (operators == 0 && functions == 0) return false;
    if (numbers < 2 && functions == 0 && strchr(expr, '!') == NULL && strstr(expr, "/100") == NULL) return false;

    double value;
    if (!evaluateExpression(expr, degrees, &value)) return false;

    // Tidy the display: single spaces, no space after "(" or before ")".
    char shown[256];
    int s = 0;
    for (const char* q = disp; *q && s < (int)sizeof(shown) - 2; q++)
    {
        if (*q == ' ')
        {
            if (s == 0 || shown[s - 1] == ' ' || shown[s - 1] == '(' || q[1] == ')' || q[1] == ' ' || q[1] == '\0') continue;
            if (q[1] == '(' && isalpha((unsigned char)shown[s - 1])) continue; // "sqrt(2)"
        }
        shown[s++] = *q;
    }
    while (s > 0 && shown[s - 1] == ' ') s--;
    shown[s] = '\0';

    char valueText[64];
    formatNumber(value, valueText, sizeof(valueText));
    snprintf(out, (size_t)outSize, "%s = %s%s.", shown, valueText, degrees ? " (angles in degrees)" : "");
    return true;
}
