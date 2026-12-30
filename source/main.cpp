#include <3ds.h>
#include <citro2d.h>
#include <curl/curl.h>
#include <malloc.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// libcurl + mbedtls のTLS通信でスタック不足にならないよう 128KB 確保
extern "C" {
    u32 __stacksize__ = 128 * 1024;
}

static constexpr size_t SOC_BUFFERSIZE = 0x100000; // 1 MiB
static constexpr const char* API_KEY_DIR_BASE = "sdmc:/3ds";
static constexpr const char* API_KEY_DIR      = "sdmc:/3ds/Gemini3DS";
static constexpr const char* API_KEY_PATH     = "sdmc:/3ds/Gemini3DS/api_key.txt";
static constexpr const char* GEMINI_API_BASE  = "https://generativelanguage.googleapis.com/v1beta/models/";

// ※ モデルIDが見つからない(404)場合は、Google AI Studio で有効なモデル名に変更してください
static const char* CHAT_MODELS[] = {
    "gemini-2.5-flash",
    "gemini-2.0-flash"
};
static constexpr int NUM_CHAT_MODELS = static_cast<int>(sizeof(CHAT_MODELS) / sizeof(CHAT_MODELS[0]));

// 画面レイアウト定数
static constexpr float TOP_W = 400.0f;
static constexpr float TOP_H = 240.0f;
static constexpr float BOT_W = 320.0f;
static constexpr float BOT_H = 240.0f;
static constexpr float REPLY_SCALE = 0.45f;
static constexpr float REPLY_LINE_H = 14.0f;
static constexpr int   REPLY_VISIBLE_LINES = 14;
static constexpr float REPLY_MAX_UNITS = 39.0f; // 半角換算の1行上限

// ============================================================
// 文字列・UTF-8 ユーティリティ
// ============================================================

static std::string trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[start]);
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++start;
        else break;
    }
    size_t end = s.size();
    while (end > start) {
        unsigned char c = static_cast<unsigned char>(s[end - 1]);
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') --end;
        else break;
    }
    return s.substr(start, end - start);
}

static void appendUtf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.append("\xEF\xBF\xBD", 3); // U+FFFD
    }
}

static std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char ch : s) {
        unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(ch);
                }
                break;
        }
    }
    return out;
}

static float utf8CharWidthUnits(unsigned char leadByte) {
    if (leadByte < 0x80) return 1.0f;
    if ((leadByte & 0xE0) == 0xC0) return 1.5f;
    if ((leadByte & 0xF0) == 0xE0) return 1.9f; // 日本語など
    return 2.0f;                                // 絵文字など
}

static size_t utf8SeqLen(unsigned char leadByte) {
    if (leadByte < 0x80) return 1;
    if ((leadByte & 0xE0) == 0xC0) return 2;
    if ((leadByte & 0xF0) == 0xE0) return 3;
    if ((leadByte & 0xF8) == 0xF0) return 4;
    return 1;
}

static float estimateLineUnits(const std::string& s) {
    float units = 0.0f;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        units += utf8CharWidthUnits(c);
        size_t step = utf8SeqLen(c);
        i += (i + step <= s.size()) ? step : 1;
    }
    return units;
}

static std::vector<std::string> wrapTextUtf8(const std::string& text, float maxUnits) {
    std::vector<std::string> lines;
    std::string cur;
    float curW = 0.0f;
    size_t lastSpace = std::string::npos;

    size_t i = 0;
    while (i < text.size()) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == '\r') {
            ++i;
            continue;
        }
        if (c == '\n') {
            lines.push_back(cur);
            cur.clear();
            curW = 0.0f;
            lastSpace = std::string::npos;
            ++i;
            continue;
        }

        size_t step = utf8SeqLen(c);
        if (i + step > text.size()) step = 1;
        float w = utf8CharWidthUnits(c);

        if (curW + w > maxUnits && !cur.empty()) {
            if (lastSpace != std::string::npos && lastSpace > 0 && c != ' ') {
                lines.push_back(cur.substr(0, lastSpace));
                std::string tail = cur.substr(lastSpace + 1);
                cur = tail;
                curW = estimateLineUnits(cur);
                lastSpace = std::string::npos;
                if (curW + w > maxUnits && !cur.empty()) {
                    lines.push_back(cur);
                    cur.clear();
                    curW = 0.0f;
                }
            } else {
                lines.push_back(cur);
                cur.clear();
                curW = 0.0f;
                lastSpace = std::string::npos;
                if (c == ' ') {
                    ++i;
                    continue;
                }
            }
        }

        if (c == ' ') lastSpace = cur.size();
        cur.append(text, i, step);
        curW += w;
        i += step;
    }

    lines.push_back(cur);
    return lines;
}

static std::string truncateUtf8(const std::string& text, float maxUnits) {
    std::string out;
    float wSum = 0.0f;
    size_t i = 0;
    while (i < text.size()) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == '\r' || c == '\n') {
            out.push_back(' ');
            wSum += 1.0f;
            ++i;
            continue;
        }
        size_t step = utf8SeqLen(c);
        if (i + step > text.size()) step = 1;
        float w = utf8CharWidthUnits(c);
        if (wSum + w > maxUnits) {
            out += "...";
            break;
        }
        out.append(text, i, step);
        wSum += w;
        i += step;
    }
    return out;
}

// ============================================================
// 最小 JSON パーサー（例外なし / 外部ライブラリ不要）
// ============================================================

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolVal = false;
    double numVal = 0.0;
    std::string strVal;
    std::vector<JsonValue> arrVal;
    std::vector<std::string> objKeys;
    std::vector<JsonValue> objVals;

    const JsonValue* get(const char* key) const {
        if (type != Type::Object) return nullptr;
        for (size_t i = 0; i < objKeys.size(); ++i) {
            if (objKeys[i] == key) return &objVals[i];
        }
        return nullptr;
    }

    const JsonValue* at(size_t idx) const {
        if (type != Type::Array || idx >= arrVal.size()) return nullptr;
        return &arrVal[idx];
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& input) : s(input), pos(0) {}

    bool parse(JsonValue& out) {
        skipWs();
        if (!parseValue(out, 0)) return false;
        skipWs();
        return pos == s.size();
    }

private:
    const std::string& s;
    size_t pos;

    static int hexDigit(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    void skipWs() {
        while (pos < s.size()) {
            char c = s[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
            else break;
        }
    }

    bool parseHex4(uint32_t& out) {
        if (pos + 4 > s.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int d = hexDigit(s[pos + i]);
            if (d < 0) return false;
            v = (v << 4) | static_cast<uint32_t>(d);
        }
        pos += 4;
        out = v;
        return true;
    }

    bool parseStringRaw(std::string& out) {
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= s.size()) return false;
                char esc = s[pos++];
                switch (esc) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parseHex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos + 2 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t low = 0;
                                if (parseHex4(low) && low >= 0xDC00 && low <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                } else {
                                    cp = 0xFFFD;
                                }
                            } else {
                                cp = 0xFFFD;
                            }
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            cp = 0xFFFD;
                        }
                        appendUtf8(out, cp);
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parseNumber(JsonValue& out) {
        size_t start = pos;
        if (pos < s.size() && s[pos] == '-') ++pos;
        if (pos >= s.size()) return false;
        if (s[pos] == '0') {
            ++pos;
        } else if (s[pos] >= '1' && s[pos] <= '9') {
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        } else {
            return false;
        }
        if (pos < s.size() && s[pos] == '.') {
            ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        std::string token = s.substr(start, pos - start);
        out.type = JsonValue::Type::Number;
        out.numVal = std::strtod(token.c_str(), nullptr);
        return true;
    }

    bool parseValue(JsonValue& out, int depth) {
        if (depth > 32) return false;
        skipWs();
        if (pos >= s.size()) return false;
        char c = s[pos];

        if (c == 'n') {
            if (s.compare(pos, 4, "null") == 0) {
                pos += 4;
                out.type = JsonValue::Type::Null;
                return true;
            }
            return false;
        }
        if (c == 't') {
            if (s.compare(pos, 4, "true") == 0) {
                pos += 4;
                out.type = JsonValue::Type::Bool;
                out.boolVal = true;
                return true;
            }
            return false;
        }
        if (c == 'f') {
            if (s.compare(pos, 5, "false") == 0) {
                pos += 5;
                out.type = JsonValue::Type::Bool;
                out.boolVal = false;
                return true;
            }
            return false;
        }
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parseStringRaw(out.strVal);
        }
        if (c == '[') {
            ++pos;
            out.type = JsonValue::Type::Array;
            skipWs();
            if (pos < s.size() && s[pos] == ']') {
                ++pos;
                return true;
            }
            while (pos < s.size()) {
                JsonValue elem;
                if (!parseValue(elem, depth + 1)) return false;
                out.arrVal.push_back(elem);
                skipWs();
                if (pos >= s.size()) return false;
                if (s[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (s[pos] == ']') {
                    ++pos;
                    return true;
                }
                return false;
            }
            return false;
        }
        if (c == '{') {
            ++pos;
            out.type = JsonValue::Type::Object;
            skipWs();
            if (pos < s.size() && s[pos] == '}') {
                ++pos;
                return true;
            }
            while (pos < s.size()) {
                skipWs();
                std::string key;
                if (!parseStringRaw(key)) return false;
                skipWs();
                if (pos >= s.size() || s[pos] != ':') return false;
                ++pos;
                JsonValue val;
                if (!parseValue(val, depth + 1)) return false;
                out.objKeys.push_back(key);
                out.objVals.push_back(val);
                skipWs();
                if (pos >= s.size()) return false;
                if (s[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (s[pos] == '}') {
                    ++pos;
                    return true;
                }
                return false;
            }
            return false;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parseNumber(out);
        }
        return false;
    }
};

// ============================================================
// API キー保存 / 読み込み
// ============================================================

static std::string loadApiKey() {
    FILE* fp = std::fopen(API_KEY_PATH, "rb");
    if (!fp) return "";
    std::string data;
    char buf[256];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
        data.append(buf, n);
    }
    std::fclose(fp);
    return trim(data);
}

static void saveApiKey(const std::string& key) {
    mkdir(API_KEY_DIR_BASE, 0777);
    mkdir(API_KEY_DIR, 0777);
    FILE* fp = std::fopen(API_KEY_PATH, "wb");
    if (!fp) return;
    std::fwrite(key.data(), 1, key.size(), fp);
    std::fclose(fp);
}

// ============================================================
// Gemini API 通信
// ============================================================

struct ChatMessage {
    std::string role; // "user" or "model"
    std::string text;
};

static size_t curlWriteCallback(void* contents, size_t size, size_t nmemb, void* userp) {
    size_t total = size * nmemb;
    auto* out = static_cast<std::string*>(userp);
    out->append(static_cast<const char*>(contents), total);
    return total;
}

static std::string buildGeminiPayload(
    const std::vector<ChatMessage>& messages,
    const std::string& systemMessage,
    float temperature,
    float topP
) {
    std::string json;
    json.reserve(512);
    json += "{";
    if (!systemMessage.empty()) {
        json += "\"system_instruction\":{\"parts\":[{\"text\":\"";
        json += jsonEscape(systemMessage);
        json += "\"}]},";
    }
    json += "\"contents\":[";
    for (size_t i = 0; i < messages.size(); ++i) {
        if (i > 0) json += ",";
        json += "{\"role\":\"";
        json += (messages[i].role == "model") ? "model" : "user";
        json += "\",\"parts\":[{\"text\":\"";
        json += jsonEscape(messages[i].text);
        json += "\"}]}";
    }
    char cfg[128];
    std::snprintf(cfg, sizeof(cfg),
                  "],\"generationConfig\":{\"temperature\":%.2f,\"topP\":%.2f}}",
                  temperature, topP);
    json += cfg;
    return json;
}

struct ApiResult {
    bool ok = false;
    std::string replyText;
    std::string displayText;
    std::string tokenInfo;
};

static ApiResult sendGeminiRequest(
    const std::string& apiKey,
    const char* modelId,
    const std::vector<ChatMessage>& messages,
    const std::string& systemMessage,
    float temperature,
    float topP
) {
    ApiResult res;

    CURL* curl = curl_easy_init();
    if (!curl) {
        res.displayText = "Error: Failed to initialize libcurl.";
        return res;
    }

    std::string url = std::string(GEMINI_API_BASE) + modelId + ":generateContent";
    std::string payload = buildGeminiPayload(messages, systemMessage, temperature, topP);
    std::string responseBody;

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, "Expect:");
    std::string keyHeader = "x-goog-api-key: " + apiKey;
    headers = curl_slist_append(headers, keyHeader.c_str());

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(payload.size()));
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curlWriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &responseBody);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "Gemini3DS/1.0");
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 15L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L);

    // 3DS は標準で CA 証明書バンドルを持たないため検証をスキップしています。
    // 公開・常用する場合は romfs:/cacert.pem を同梱して CURLOPT_CAINFO を設定し、検証を有効にしてください。
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 0L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 0L);

    CURLcode curlCode = curl_easy_perform(curl);
    long httpCode = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode);

    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (curlCode != CURLE_OK) {
        res.displayText = std::string("Network Error: ") + curl_easy_strerror(curlCode);
        return res;
    }

    if (responseBody.empty()) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "Error: Empty response (HTTP %ld)", httpCode);
        res.displayText = buf;
        return res;
    }

    JsonValue root;
    JsonParser parser(responseBody);
    if (!parser.parse(root)) {
        char hdr[64];
        std::snprintf(hdr, sizeof(hdr), "HTTP %ld (JSON Parse Error): ", httpCode);
        res.displayText = std::string(hdr) + responseBody.substr(0, 300);
        return res;
    }

    const JsonValue* candidates = root.get("candidates");
    const JsonValue* cand0 = candidates ? candidates->at(0) : nullptr;
    if (cand0) {
        const JsonValue* content = cand0->get("content");
        const JsonValue* parts = content ? content->get("parts") : nullptr;
        std::string textOut;
        if (parts && parts->type == JsonValue::Type::Array) {
            for (const auto& part : parts->arrVal) {
                const JsonValue* thought = part.get("thought");
                if (thought && thought->type == JsonValue::Type::Bool && thought->boolVal) {
                    continue;
                }
                const JsonValue* txt = part.get("text");
                if (txt && txt->type == JsonValue::Type::String) {
                    textOut += txt->strVal;
                }
            }
        }

        if (!textOut.empty()) {
            res.ok = true;
            res.replyText = textOut;
            res.displayText = textOut;
            const JsonValue* usage = root.get("usageMetadata");
            const JsonValue* total = usage ? usage->get("totalTokenCount") : nullptr;
            if (total && total->type == JsonValue::Type::Number) {
                char tbuf[48];
                std::snprintf(tbuf, sizeof(tbuf), "Tokens: %lld", static_cast<long long>(std::llround(total->numVal)));
                res.tokenInfo = tbuf;
            }
        } else {
            const JsonValue* reason = cand0->get("finishReason");
            res.displayText = "No text returned (finishReason: " +
                ((reason && reason->type == JsonValue::Type::String) ? reason->strVal : std::string("UNKNOWN")) + ")";
        }
        return res;
    }

    const JsonValue* errObj = root.get("error");
    const JsonValue* errMsg = errObj ? errObj->get("message") : nullptr;
    if (errMsg && errMsg->type == JsonValue::Type::String) {
        const JsonValue* errCode = errObj->get("code");
        long codeNum = (errCode && errCode->type == JsonValue::Type::Number)
            ? static_cast<long>(std::llround(errCode->numVal))
            : httpCode;
        char hdr[48];
        std::snprintf(hdr, sizeof(hdr), "API Error (%ld): ", codeNum);
        res.displayText = std::string(hdr) + errMsg->strVal;
        return res;
    }

    char hdr[48];
    std::snprintf(hdr, sizeof(hdr), "Error (%ld): ", httpCode);
    res.displayText = std::string(hdr) + responseBody.substr(0, 300);
    return res;
}

// ============================================================
// ソフトウェアキーボード入力（UTF-8）
// ============================================================

static char g_inputBuf[1024];

static bool promptText(const char* hint, const std::string& initial, std::string& out) {
    SwkbdState swkbd;
    swkbdInit(&swkbd, SWKBD_TYPE_NORMAL, 2, static_cast<int>(sizeof(g_inputBuf) - 1));
    swkbdSetHintText(&swkbd, hint);
    if (!initial.empty()) {
        swkbdSetInitialText(&swkbd, initial.c_str());
    }
    swkbdSetValidation(&swkbd, SWKBD_NOTEMPTY_NOTBLANK, 0, 0);
    swkbdSetButton(&swkbd, SWKBD_BUTTON_LEFT, "Cancel", false);
    swkbdSetButton(&swkbd, SWKBD_BUTTON_RIGHT, "OK", true);

    std::memset(g_inputBuf, 0, sizeof(g_inputBuf));
    SwkbdButton btn = swkbdInputText(&swkbd, g_inputBuf, sizeof(g_inputBuf));
    if (btn == SWKBD_BUTTON_RIGHT) {
        out = trim(g_inputBuf);
        return !out.empty();
    }
    return false;
}

// ============================================================
// 描画ヘルパー
// ============================================================

static C2D_TextBuf g_uiBuf = nullptr;
static C2D_TextBuf g_replyBuf = nullptr;

static void drawText(C2D_TextBuf buf, const char* str, float x, float y, float scale, u32 color, u32 flags = C2D_WithColor) {
    C2D_Text t;
    C2D_TextParse(&t, buf, str);
    C2D_TextOptimize(&t);
    C2D_DrawText(&t, flags, x, y, 0.5f, scale, scale, color);
}

static void drawTextCentered(C2D_TextBuf buf, const char* str, float cx, float y, float scale, u32 color) {
    drawText(buf, str, cx, y, scale, color, C2D_AlignCenter | C2D_WithColor);
}

// ============================================================
// アプリ状態
// ============================================================

enum class ScreenMode {
    MainMenu,
    Settings
};

static float clampRound(float val, float minV, float maxV) {
    val = std::floor(val * 100.0f + 0.5f) / 100.0f;
    if (val < minV) return minV;
    if (val > maxV) return maxV;
    return val;
}

int main(int argc, char* argv[]) {
    gfxInitDefault();
    C3D_Init(C3D_DEFAULT_CMDBUF_SIZE);
    C2D_Init(C2D_DEFAULT_MAX_OBJECTS);
    C2D_Prepare();

    C3D_RenderTarget* top = C2D_CreateScreenTarget(GFX_TOP, GFX_LEFT);
    C3D_RenderTarget* bottom = C2D_CreateScreenTarget(GFX_BOTTOM, GFX_LEFT);

    g_uiBuf = C2D_TextBufNew(4096);
    g_replyBuf = C2D_TextBufNew(8192);

    // ネットワーク初期化
    void* socBuffer = memalign(0x1000, SOC_BUFFERSIZE);
    bool netReady = false;
    if (socBuffer && R_SUCCEEDED(socInit(static_cast<u32*>(socBuffer), SOC_BUFFERSIZE))) {
        netReady = (curl_global_init(CURL_GLOBAL_DEFAULT) == CURLE_OK);
    }

    // カラー定義
    const u32 clrBg     = C2D_Color32(255, 255, 255, 255);
    const u32 clrText   = C2D_Color32(20, 20, 20, 255);
    const u32 clrMuted  = C2D_Color32(110, 110, 110, 255);
    const u32 clrAccent = C2D_Color32(215, 45, 45, 255);
    const u32 clrLine   = C2D_Color32(220, 220, 220, 255);

    // 状態変数
    ScreenMode mode = ScreenMode::MainMenu;
    int menuSel = 0;

    std::string apiKey = loadApiKey();
    std::string systemMessage = "You are a helpful assistant.";
    std::string lastQuestion;
    std::string lastModelReply;
    std::string displayText = netReady
        ? (apiKey.empty() ? "Select [Set API Key] to enter your Gemini API key." : "Ready. Select [Ask Question] to begin.")
        : "Error: Failed to initialize 3DS network (socInit).";
    std::string tokenInfo;
    std::vector<ChatMessage> history;

    int modelIdx = 0;
    float temperature = 1.0f;
    float topP = 0.95f;

    bool needWrap = true;
    std::vector<std::string> wrappedLines;
    int scrollLine = 0;

    bool pendingSend = false;
    bool pendingIsContinue = false;
    std::string pendingPrompt;

    auto setDisplay = [&](const std::string& text) {
        displayText = text;
        scrollLine = 0;
        needWrap = true;
    };

    // 表示中の行だけ g_replyBuf にパース
    std::vector<C2D_Text> cachedLineTexts;
    int cachedScroll = -1;
    bool replyBufDirty = true;

    int scrollHoldTimer = 0;

    while (aptMainLoop()) {
        hidScanInput();
        u32 kDown = hidKeysDown();
        u32 kHeld = hidKeysHeld();

        if (kDown & KEY_START) break;

        if (!pendingSend) {
            int itemCount = 5;

            if (kDown & KEY_DUP) {
                menuSel = (menuSel - 1 + itemCount) % itemCount;
            } else if (kDown & KEY_DDOWN) {
                menuSel = (menuSel + 1) % itemCount;
            }

            if (mode == ScreenMode::Settings) {
                if (kDown & KEY_DLEFT) {
                    if (menuSel == 0 && modelIdx > 0) --modelIdx;
                    else if (menuSel == 1) temperature = clampRound(temperature - 0.1f, 0.0f, 2.0f);
                    else if (menuSel == 2) topP = clampRound(topP - 0.05f, 0.0f, 1.0f);
                } else if (kDown & KEY_DRIGHT) {
                    if (menuSel == 0 && modelIdx < NUM_CHAT_MODELS - 1) ++modelIdx;
                    else if (menuSel == 1) temperature = clampRound(temperature + 0.1f, 0.0f, 2.0f);
                    else if (menuSel == 2) topP = clampRound(topP + 0.05f, 0.0f, 1.0f);
                } else if (kDown & KEY_B) {
                    mode = ScreenMode::MainMenu;
                    menuSel = 4;
                } else if (kDown & KEY_A) {
                    if (menuSel == 3) {
                        temperature = 1.0f;
                        topP = 0.95f;
                    } else if (menuSel == 4) {
                        mode = ScreenMode::MainMenu;
                        menuSel = 4;
                    }
                }
            } else {
                if (kDown & KEY_A) {
                    std::string entered;
                    if (menuSel == 0) { // Ask Question
                        if (apiKey.empty()) {
                            setDisplay("Please set your Gemini API key first.");
                        } else if (!netReady) {
                            setDisplay("Network is not ready.");
                        } else if (promptText("Ask Gemini...", "", entered)) {
                            pendingSend = true;
                            pendingIsContinue = false;
                            pendingPrompt = entered;
                            lastQuestion = entered;
                            tokenInfo.clear();
                        }
                    } else if (menuSel == 1) { // Continue Chat
                        if (apiKey.empty()) {
                            setDisplay("Please set your Gemini API key first.");
                        } else if (lastModelReply.empty()) {
                            setDisplay("No previous reply yet. Use [Ask Question] first.");
                        } else if (promptText("Continue chat...", "", entered)) {
                            pendingSend = true;
                            pendingIsContinue = true;
                            pendingPrompt = entered;
                            lastQuestion = entered;
                            tokenInfo.clear();
                        }
                    } else if (menuSel == 2) { // Set System Message
                        if (promptText("System message...", systemMessage, entered)) {
                            systemMessage = entered;
                            setDisplay("System message updated.");
                        }
                    } else if (menuSel == 3) { // Set API Key
                        if (promptText("Enter Gemini API Key", "", entered)) {
                            apiKey = entered;
                            saveApiKey(apiKey);
                            setDisplay("API key saved to " + std::string(API_KEY_PATH));
                        }
                    } else if (menuSel == 4) { // Settings
                        mode = ScreenMode::Settings;
                        menuSel = 0;
                    }
                }
            }

            // 長文回答スクロール（C-Pad 上下 または L / R）
            int maxScroll = std::max(0, static_cast<int>(wrappedLines.size()) - REPLY_VISIBLE_LINES);
            if (kDown & KEY_L) {
                scrollLine = std::max(0, scrollLine - REPLY_VISIBLE_LINES / 2);
            } else if (kDown & KEY_R) {
                scrollLine = std::min(maxScroll, scrollLine + REPLY_VISIBLE_LINES / 2);
            }

            if (kHeld & (KEY_CPAD_UP | KEY_CPAD_DOWN)) {
                if (scrollHoldTimer == 0 || (scrollHoldTimer > 16 && scrollHoldTimer % 3 == 0)) {
                    if (kHeld & KEY_CPAD_UP) scrollLine = std::max(0, scrollLine - 1);
                    if (kHeld & KEY_CPAD_DOWN) scrollLine = std::min(maxScroll, scrollLine + 1);
                }
                ++scrollHoldTimer;
            } else {
                scrollHoldTimer = 0;
            }
        }

        if (needWrap) {
            wrappedLines = wrapTextUtf8(displayText, REPLY_MAX_UNITS);
            needWrap = false;
            replyBufDirty = true;
        }
        int maxScroll = std::max(0, static_cast<int>(wrappedLines.size()) - REPLY_VISIBLE_LINES);
        if (scrollLine > maxScroll) scrollLine = maxScroll;

        if (replyBufDirty || cachedScroll != scrollLine) {
            C2D_TextBufClear(g_replyBuf);
            cachedLineTexts.clear();
            int endLine = std::min(static_cast<int>(wrappedLines.size()), scrollLine + REPLY_VISIBLE_LINES);
            for (int i = scrollLine; i < endLine; ++i) {
                C2D_Text t;
                C2D_TextParse(&t, g_replyBuf, wrappedLines[i].c_str());
                C2D_TextOptimize(&t);
                cachedLineTexts.push_back(t);
            }
            cachedScroll = scrollLine;
            replyBufDirty = false;
        }

        // フレーム描画
        C2D_TextBufClear(g_uiBuf);
        C3D_FrameBegin(C3D_FRAME_SYNCDRAW);

        // ---- 上画面 ----
        C2D_TargetClear(top, clrBg);
        C2D_SceneBegin(top);

        drawTextCentered(g_uiBuf, "Gemini3DS", TOP_W / 2.0f, 12.0f, 0.90f, clrText);
        drawTextCentered(g_uiBuf, "C++ (libctru + citro2d + libcurl)", TOP_W / 2.0f, 40.0f, 0.38f, clrMuted);
        C2D_DrawRectSolid(20.0f, 58.0f, 0.4f, TOP_W - 40.0f, 1.0f, clrLine);

        if (mode == ScreenMode::Settings) {
            char tempStr[48], topPStr[48];
            std::snprintf(tempStr, sizeof(tempStr), "Temperature: %.2f", temperature);
            std::snprintf(topPStr, sizeof(topPStr), "Top P: %.2f", topP);
            std::string modelStr = std::string("Model: ") + CHAT_MODELS[modelIdx];

            const char* labels[5] = {
                modelStr.c_str(),
                tempStr,
                topPStr,
                "Reset to Defaults",
                "Back"
            };
            float y = 72.0f;
            for (int i = 0; i < 5; ++i) {
                std::string line = (i == menuSel) ? (std::string("> ") + labels[i] + " <") : std::string(labels[i]);
                drawTextCentered(g_uiBuf, line.c_str(), TOP_W / 2.0f, y, 0.56f, (i == menuSel) ? clrAccent : clrText);
                y += 22.0f;
            }
            drawTextCentered(g_uiBuf, "D-Pad Left/Right: Change  B: Back", TOP_W / 2.0f, 218.0f, 0.38f, clrMuted);
        } else {
            const char* labels[5] = {
                "Ask Question",
                "Continue Chat",
                "Set System Message",
                apiKey.empty() ? "Set API Key (Not Set)" : "Set API Key (Saved)",
                "Settings"
            };
            float y = 70.0f;
            for (int i = 0; i < 5; ++i) {
                std::string line = (i == menuSel) ? (std::string("> ") + labels[i] + " <") : std::string(labels[i]);
                drawTextCentered(g_uiBuf, line.c_str(), TOP_W / 2.0f, y, 0.62f, (i == menuSel) ? clrAccent : clrText);
                y += 23.0f;
            }
            if (!lastQuestion.empty()) {
                std::string q = "\"" + truncateUtf8(lastQuestion, 46.0f) + "\"";
                drawTextCentered(g_uiBuf, q.c_str(), TOP_W / 2.0f, 198.0f, 0.40f, clrMuted);
            }
            drawTextCentered(g_uiBuf, "D-Pad: Move  A: Select  Start: Exit", TOP_W / 2.0f, 218.0f, 0.38f, clrMuted);
        }

        // ---- 下画面 ----
        C2D_TargetClear(bottom, clrBg);
        C2D_SceneBegin(bottom);

        if (pendingSend) {
            drawTextCentered(g_uiBuf, "Thinking...", BOT_W / 2.0f, 102.0f, 0.85f, clrText);
            drawTextCentered(g_uiBuf, CHAT_MODELS[modelIdx], BOT_W / 2.0f, 132.0f, 0.40f, clrMuted);
        } else {
            float y = 8.0f;
            for (const auto& t : cachedLineTexts) {
                C2D_DrawText(&t, C2D_WithColor, 10.0f, y, 0.5f, REPLY_SCALE, REPLY_SCALE, clrText);
                y += REPLY_LINE_H;
            }

            C2D_DrawRectSolid(8.0f, 214.0f, 0.4f, BOT_W - 16.0f, 1.0f, clrLine);
            if (!tokenInfo.empty()) {
                drawText(g_uiBuf, tokenInfo.c_str(), 10.0f, 219.0f, 0.38f, clrMuted);
            }
            if (maxScroll > 0) {
                char sbuf[48];
                std::snprintf(sbuf, sizeof(sbuf), "L/R/C-Pad %d/%d", scrollLine + 1, maxScroll + 1);
                drawText(g_uiBuf, sbuf, BOT_W - 10.0f, 219.0f, 0.38f, clrMuted, C2D_AlignRight | C2D_WithColor);
            }
        }

        C3D_FrameEnd(0);

        // "Thinking..." を描画した直後にブロッキング通信を実行
        if (pendingSend) {
            std::vector<ChatMessage> reqMessages;
            if (pendingIsContinue && !lastModelReply.empty()) {
                reqMessages = history;
                reqMessages.push_back({"model", lastModelReply});
            }
            reqMessages.push_back({"user", pendingPrompt});

            ApiResult res = sendGeminiRequest(
                apiKey,
                CHAT_MODELS[modelIdx],
                reqMessages,
                systemMessage,
                temperature,
                topP
            );

            if (res.ok) {
                history = reqMessages;
                lastModelReply = res.replyText;
                tokenInfo = res.tokenInfo;
            } else {
                tokenInfo.clear();
            }
            setDisplay(res.displayText);
            pendingSend = false;
        }
    }

    C2D_TextBufDelete(g_replyBuf);
    C2D_TextBufDelete(g_uiBuf);

    if (netReady) {
        curl_global_cleanup();
    }
    if (socBuffer) {
        socExit();
        free(socBuffer);
    }

    C2D_Fini();
    C3D_Fini();
    gfxExit();
    return 0;
}
