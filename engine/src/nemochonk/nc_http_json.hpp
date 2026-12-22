// engine/src/nemochonk/nc_http_json.hpp - CUDA-free RFC 8259 JSON parser and OpenAI chat message
// extractor shared by nc_http_server.hpp and nc_seats_test.cpp.
#pragma once

#include "nc_tekken.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk {
namespace http_detail {

// Minimal RFC 8259 JSON value for OpenAI chat/completions requests.
struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
    JVal* get_mut(const std::string& k) {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
    std::string as_str(const std::string& def = "") const { return type == Str ? s : def; }
    double as_num(double def = 0.0) const { return type == Num ? n : def; }
    int as_int(int def = 0) const { return type == Num ? (int)std::llround(n) : def; }
    bool as_bool(bool def = false) const { return type == Bool ? b : def; }

    static void append_escaped(std::ostringstream& os, const std::string& s) {
        os << '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"':  os << "\\\""; break;
                case '\\': os << "\\\\"; break;
                case '\b': os << "\\b"; break;
                case '\f': os << "\\f"; break;
                case '\n': os << "\\n"; break;
                case '\r': os << "\\r"; break;
                case '\t': os << "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        os << buf;
                    } else {
                        os << (char)c;
                    }
            }
        }
        os << '"';
    }

    void dump_to(std::ostringstream& os) const {
        switch (type) {
            case Null: os << "null"; break;
            case Bool: os << (b ? "true" : "false"); break;
            case Num: {
                double iv = 0.0;
                if (std::isfinite(n) && std::modf(n, &iv) == 0.0 && std::fabs(n) < 9e15) {
                    os << (long long)iv;
                } else {
                    os << n;
                }
                break;
            }
            case Str: append_escaped(os, s); break;
            case Arr:
                os << '[';
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i > 0) os << ',';
                    arr[i].dump_to(os);
                }
                os << ']';
                break;
            case Obj:
                os << '{';
                bool first = true;
                for (const auto& kv : obj) {
                    if (!first) os << ',';
                    first = false;
                    append_escaped(os, kv.first);
                    os << ':';
                    kv.second.dump_to(os);
                }
                os << '}';
                break;
        }
    }

    std::string dump() const {
        std::ostringstream os;
        dump_to(os);
        return os.str();
    }
};

struct JParser {
    const std::string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size()) {
            unsigned char c = (unsigned char)src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
            else break;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back((char)(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > src.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src[pos++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    // Linear-time string parser: scans raw spans without per-byte reallocations,
    // doing a single exact-size assign for unescaped strings (such as large base64 data URLs).
    bool parse_string(std::string& out) {
        if (pos >= src.size() || src[pos] != '"') return false;
        ++pos;
        const size_t n = src.size();
        const char* data = src.data();

        // Fast path: scan until '"' or '\\'.
        size_t p = pos;
        while (p < n && data[p] != '"' && data[p] != '\\') ++p;
        if (p < n && data[p] == '"') {
            out.assign(data + pos, p - pos);
            pos = p + 1;
            return true;
        }

        out.clear();
        if (p > pos) out.append(data + pos, p - pos);
        pos = p;
        while (pos < n) {
            size_t run = pos;
            while (run < n && data[run] != '"' && data[run] != '\\') ++run;
            if (run > pos) {
                out.append(data + pos, run - pos);
                pos = run;
            }
            if (pos >= n) return false;
            char c = data[pos++];
            if (c == '"') return true;
            // c == '\\'
            if (pos >= n) return false;
            char e = data[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= n &&
                        data[pos] == '\\' && data[pos + 1] == 'u') {
                        pos += 2;
                        uint32_t lo = 0;
                        if (!parse_hex4(lo)) return false;
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: out.push_back(e); break;
            }
        }
        return false;
    }

    bool parse_value(JVal& out, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (pos >= src.size()) return false;
        char c = src[pos];
        if (c == '"') {
            out.type = JVal::Str;
            return parse_string(out.s);
        }
        if (c == '{') {
            out.type = JVal::Obj;
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
            while (pos < src.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= src.size() || src[pos] != ':') return false;
                ++pos;
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.obj[std::move(k)] = std::move(v);
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JVal::Arr;
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
            while (pos < src.size()) {
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (src.compare(pos, 4, "true") == 0) { out.type = JVal::Bool; out.b = true; pos += 4; return true; }
        if (src.compare(pos, 5, "false") == 0) { out.type = JVal::Bool; out.b = false; pos += 5; return true; }
        if (src.compare(pos, 4, "null") == 0) { out.type = JVal::Null; pos += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = src.c_str() + pos;
            char* endp = nullptr;
            double v = std::strtod(start, &endp);
            if (endp == start) return false;
            out.type = JVal::Num;
            out.n = v;
            pos = (size_t)(endp - src.c_str());
            return true;
        }
        return false;
    }
};

static inline std::string extract_image_url_from_part(const JVal& part) {
    const auto* iu = part.get("image_url");
    if (iu && iu->type == JVal::Obj) {
        if (const auto* u = iu->get("url"); u && u->type == JVal::Str && !u->s.empty()) {
            return u->s;
        }
    } else if (iu && iu->type == JVal::Str && !iu->s.empty()) {
        return iu->s;
    }
    if (const auto* u = part.get("url"); u && u->type == JVal::Str && !u->s.empty()) {
        return u->s;
    }
    return {};
}

static inline bool has_image_url_in_part(const JVal& part) {
    const auto* iu = part.get("image_url");
    if (iu && iu->type == JVal::Obj) {
        if (const auto* u = iu->get("url"); u && u->type == JVal::Str && !u->s.empty()) return true;
    } else if (iu && iu->type == JVal::Str && !iu->s.empty()) {
        return true;
    }
    if (const auto* u = part.get("url"); u && u->type == JVal::Str && !u->s.empty()) return true;
    return false;
}

// Move-extract the image URL string from a parsed JSON part to avoid duplicating 100+ MiB data URLs.
static inline std::string take_image_url_from_part(JVal& part) {
    auto* iu = part.get_mut("image_url");
    if (iu && iu->type == JVal::Obj) {
        if (auto* u = iu->get_mut("url"); u && u->type == JVal::Str && !u->s.empty()) {
            std::string out = std::move(u->s);
            u->s.clear();
            return out;
        }
    } else if (iu && iu->type == JVal::Str && !iu->s.empty()) {
        std::string out = std::move(iu->s);
        iu->s.clear();
        return out;
    }
    if (auto* u = part.get_mut("url"); u && u->type == JVal::Str && !u->s.empty()) {
        std::string out = std::move(u->s);
        u->s.clear();
        return out;
    }
    return {};
}

static inline std::string extract_message_text(const JVal& content_val, std::vector<std::string>* out_image_urls = nullptr) {
    if (content_val.type == JVal::Str) return content_val.s;
    if (content_val.type == JVal::Arr) {
        std::string out;
        for (const auto& part : content_val.arr) {
            if (part.type != JVal::Obj) continue;
            const auto* t = part.get("type");
            const std::string tp = t ? t->as_str() : "";
            if (tp.empty() || tp == "text" || tp == "input_text") {
                const auto* txt = part.get("text");
                if (txt && txt->type == JVal::Str) {
                    if (!out.empty()) out.push_back('\n');
                    out += txt->s;
                }
            } else if ((tp == "image_url" || tp == "input_image") && out_image_urls) {
                std::string url = extract_image_url_from_part(part);
                if (!url.empty()) out_image_urls->push_back(std::move(url));
            }
        }
        return out;
    }
    return {};
}

// Extract message text and inline image parts in sent order (W3), moving large image URL strings
// out of `content_val` to minimize peak RAM.
// For messages without images, populates `msg.content` identically to extract_message_text
// and leaves `msg.parts` empty so text-only chats produce bit-identical token IDs.
static inline void extract_message_content(JVal& content_val,
                                           TekkenTokenizer::ChatMessage& msg,
                                           std::vector<std::string>* out_image_urls = nullptr) {
    if (content_val.type == JVal::Str) {
        msg.content = std::move(content_val.s);
        content_val.s.clear();
        return;
    }
    if (content_val.type != JVal::Arr) return;

    bool has_img = false;
    if (out_image_urls) {
        for (const auto& part : content_val.arr) {
            if (part.type != JVal::Obj) continue;
            const auto* t = part.get("type");
            const std::string tp = t ? t->as_str() : "";
            if ((tp == "image_url" || tp == "input_image") && has_image_url_in_part(part)) {
                has_img = true;
                break;
            }
        }
    }
    if (!has_img) {
        msg.content = extract_message_text(content_val, nullptr);
        return;
    }

    for (auto& part : content_val.arr) {
        if (part.type != JVal::Obj) continue;
        const auto* t = part.get("type");
        const std::string tp = t ? t->as_str() : "";
        if (tp.empty() || tp == "text" || tp == "input_text") {
            const auto* txt = part.get("text");
            if (txt && txt->type == JVal::Str && !txt->s.empty()) {
                // Consecutive text blocks within a single message follow each other as they are
                // (reference/nemochonk_dialect.py _parts_of / _merge_users).
                if (!msg.parts.empty() && !msg.parts.back().is_image) {
                    msg.parts.back().text += txt->s;
                } else {
                    msg.parts.push_back(TekkenTokenizer::ContentPart{false, txt->s, -1});
                }
            }
        } else if ((tp == "image_url" || tp == "input_image") && out_image_urls) {
            std::string url = take_image_url_from_part(part);
            if (!url.empty()) {
                const int idx = (int)out_image_urls->size();
                out_image_urls->push_back(std::move(url));
                msg.parts.push_back(TekkenTokenizer::ContentPart{true, "", idx});
            }
        }
    }
}

// Parse OpenAI `messages` array into TekkenTokenizer::ChatMessage list + ordered image URLs.
// Called directly by both HTTP servers and tested directly in nc_seats_test.cpp.
static inline void parse_openai_chat_messages(JVal& jmsgs,
                                              std::vector<TekkenTokenizer::ChatMessage>& msgs,
                                              std::vector<std::string>& image_urls) {
    msgs.clear();
    image_urls.clear();
    if (jmsgs.type != JVal::Arr) return;
    msgs.reserve(jmsgs.arr.size());
    for (auto& jm : jmsgs.arr) {
        if (jm.type != JVal::Obj) continue;
        TekkenTokenizer::ChatMessage m;
        if (const auto* r = jm.get("role")) m.role = r->as_str("user");
        const bool allow_images = (m.role != "system" && m.role != "developer" && m.role != "assistant");
        if (auto* c = jm.get_mut("content")) {
            extract_message_content(*c, m, allow_images ? &image_urls : nullptr);
        }
        if (auto* rc = jm.get_mut("reasoning_content"); rc && rc->type == JVal::Str) {
            m.reasoning_content = std::move(rc->s);
            rc->s.clear();
        }
        if (const auto* tcs = jm.get("tool_calls"); tcs && tcs->type == JVal::Arr) {
            for (const auto& jtc : tcs->arr) {
                if (jtc.type != JVal::Obj) continue;
                const JVal* jfn = jtc.get("function");
                const JVal* src = (jfn && jfn->type == JVal::Obj) ? jfn : &jtc;
                TekkenTokenizer::ToolCall tc;
                if (const auto* nm = src->get("name")) tc.name = nm->as_str();
                if (const auto* ar = src->get("arguments")) {
                    tc.arguments = (ar->type == JVal::Str) ? ar->s : ar->dump();
                }
                if (tc.arguments.empty()) tc.arguments = "{}";
                if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
            }
        }
        msgs.push_back(std::move(m));
    }
}

}  // namespace http_detail
}  // namespace strata::nemochonk
