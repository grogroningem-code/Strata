// engine/src/nemochonk/nc_http_server.hpp - Lightweight cross-platform OpenAI-compatible HTTP+SSE server for strata-nemochonk.
// Connects directly to Strata Web UI (app/host openai-chat provider), strata bench, and any OpenAI client with zero third-party deps.
#pragma once

#include "nc_engine.hpp"
#include "nc_http_json.hpp"
#include "nc_image_cache.hpp"
#include "nc_sampling.hpp"
#include "nc_slot_router.hpp"
#include "nc_tekken.hpp"
#include "nc_think_limit.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <mstcpip.h>
#  pragma comment(lib, "ws2_32.lib")
using nc_sock_t = SOCKET;
static constexpr nc_sock_t NC_INVALID_SOCK = INVALID_SOCKET;
static inline void nc_close_sock(nc_sock_t s) { if (s != INVALID_SOCKET) closesocket(s); }
static inline void nc_shutdown_sock(nc_sock_t s) { if (s != INVALID_SOCKET) ::shutdown(s, SD_BOTH); }
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <poll.h>
#  include <signal.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <unistd.h>
using nc_sock_t = int;
static constexpr nc_sock_t NC_INVALID_SOCK = -1;
static inline void nc_close_sock(nc_sock_t s) { if (s >= 0) ::close(s); }
static inline void nc_shutdown_sock(nc_sock_t s) { if (s >= 0) ::shutdown(s, SHUT_RDWR); }
#endif

static inline void nc_enable_tcp_keepalive(nc_sock_t s) {
    if (s == NC_INVALID_SOCK) return;
    int keepalive = 1;
    ::setsockopt(s, SOL_SOCKET, SO_KEEPALIVE, reinterpret_cast<const char*>(&keepalive), sizeof(keepalive));
#ifdef _WIN32
    tcp_keepalive ka{};
    ka.onoff = 1;
    ka.keepalivetime = 15000;      // 15 s idle before first probe
    ka.keepaliveinterval = 10000;  // 10 s between probes
    DWORD bytes_ret = 0;
    ::WSAIoctl(s, SIO_KEEPALIVE_VALS, &ka, sizeof(ka), nullptr, 0, &bytes_ret, nullptr, nullptr);
#else
    int idle = 15;
#  ifdef TCP_KEEPIDLE
    ::setsockopt(s, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
#  elif defined(TCP_KEEPALIVE)
    ::setsockopt(s, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof(idle));
#  endif
#  ifdef TCP_KEEPINTVL
    int intvl = 10;
    ::setsockopt(s, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
#  endif
#  ifdef TCP_KEEPCNT
    int cnt = 6;
    ::setsockopt(s, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#  endif
#endif
}

static inline bool nc_sock_peer_closed(nc_sock_t s) {
    if (s == NC_INVALID_SOCK) return true;
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = s;
    pfd.events = POLLRDNORM;
    int r = ::WSAPoll(&pfd, 1, 0);
    if (r < 0) return true;
    if (r == 0) return false;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
    if (pfd.revents & POLLRDNORM) {
        u_long avail = 0;
        if (::ioctlsocket(s, FIONREAD, &avail) == 0 && avail == 0) return true;
    }
    return false;
#else
    pollfd pfd{};
    pfd.fd = s;
    pfd.events = POLLIN;
    int r = ::poll(&pfd, 1, 0);
    if (r <= 0) return false;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
    if (pfd.revents & POLLIN) {
        char b = 0;
        ssize_t n = ::recv(s, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK);
    }
    return false;
#endif
}

namespace strata::nemochonk {

struct NcHttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string served_model_name;
    std::string default_reasoning_effort = "low";
    float default_temp = 0.0f;
    float default_top_p = 0.95f;
    float default_min_p = 0.005f;
    int default_top_k = 0;
    uint64_t default_seed = 42;
    int default_max_tokens = 2048;
    bool use_builtin_sampler = false; // set true only when sample_fn is built-in nc_sample_logits
    int think_budget = 0;             // --think-budget N: thinking token budget per block (0 = off)
    int think_nudge = 400;            // --think-nudge R: force reminder when R budget tokens remain (default 400)
    std::string think_nudge_msg = "That is enough checking. The option that holds up best is";
    std::string think_end_msg = "I'll settle on that and answer now.";
    NcThinkForcedText think_nudge_ids; // tokenized once at start
    NcThinkForcedText think_end_ids;   // tokenized once at start
    int think_revisit_count = 5;       // --think-revisit-count K: take-backs before a stage fires (default 5)
    std::vector<std::pair<int, std::string>> think_revisit_raw; // --think-revisit N:MESSAGE
    std::vector<std::string> think_revisit_phrases;             // --think-revisit-phrases A|B|C (empty = built-in)
    std::vector<NcThinkRevisitStage> think_revisit_stages;      // tokenized once at start
};

// Note: run_openai_http_server_batched invokes NcSampleFn concurrently across up to 8 threads
// (one per active chat, each with its own logits vector and mt19937_64 rng). Implementations
// must be thread-safe across distinct rng instances (no unsynchronized shared mutable state).
using NcSampleFn = std::function<int(const std::vector<float>&, float, float, float, int, std::mt19937_64&)>;

namespace http_detail {

// JVal, JParser, and OpenAI message parsers are defined in nc_http_json.hpp (CUDA-free header).

static inline std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 16);
    const size_t n = in.size();
    for (size_t i = 0; i < n;) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        switch (c) {
            case '"':  out += "\\\""; ++i; break;
            case '\\': out += "\\\\"; ++i; break;
            case '\b': out += "\\b";  ++i; break;
            case '\f': out += "\\f";  ++i; break;
            case '\n': out += "\\n";  ++i; break;
            case '\r': out += "\\r";  ++i; break;
            case '\t': out += "\\t";  ++i; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                    ++i;
                } else if (c < 0x80) {
                    out.push_back((char)c);
                    ++i;
                } else if (c >= 0xC2 && c <= 0xDF && i + 1 < n) {
                    const unsigned char c1 = static_cast<unsigned char>(in[i + 1]);
                    if ((c1 & 0xC0u) == 0x80u) {
                        out.push_back((char)c);
                        out.push_back((char)c1);
                        i += 2;
                    } else {
                        out += "\xEF\xBF\xBD";
                        ++i;
                    }
                } else if (c >= 0xE0 && c <= 0xEF && i + 2 < n) {
                    const unsigned char c1 = static_cast<unsigned char>(in[i + 1]);
                    const unsigned char c2 = static_cast<unsigned char>(in[i + 2]);
                    const bool ok = ((c1 & 0xC0u) == 0x80u) && ((c2 & 0xC0u) == 0x80u) &&
                                    !(c == 0xE0 && c1 < 0xA0) && !(c == 0xED && c1 >= 0xA0);
                    if (ok) {
                        out.push_back((char)c);
                        out.push_back((char)c1);
                        out.push_back((char)c2);
                        i += 3;
                    } else {
                        out += "\xEF\xBF\xBD";
                        ++i;
                    }
                } else if (c >= 0xF0 && c <= 0xF4 && i + 3 < n) {
                    const unsigned char c1 = static_cast<unsigned char>(in[i + 1]);
                    const unsigned char c2 = static_cast<unsigned char>(in[i + 2]);
                    const unsigned char c3 = static_cast<unsigned char>(in[i + 3]);
                    const bool ok = ((c1 & 0xC0u) == 0x80u) && ((c2 & 0xC0u) == 0x80u) && ((c3 & 0xC0u) == 0x80u) &&
                                    !(c == 0xF0 && c1 < 0x90) && !(c == 0xF4 && c1 > 0x8F);
                    if (ok) {
                        out.push_back((char)c);
                        out.push_back((char)c1);
                        out.push_back((char)c2);
                        out.push_back((char)c3);
                        i += 4;
                    } else {
                        out += "\xEF\xBF\xBD";
                        ++i;
                    }
                } else {
                    out += "\xEF\xBF\xBD";
                    ++i;
                }
                break;
        }
    }
    return out;
}

// Split any incomplete trailing UTF-8 multibyte sequence into `pending` so every SSE chunk is 100% valid UTF-8.
static inline std::string flush_complete_utf8(std::string& pending) {
    if (pending.empty()) return {};
    size_t n = pending.size();
    size_t cut = n;
    size_t start = (n >= 3) ? (n - 3) : 0;
    for (size_t i = n; i > start; --i) {
        unsigned char b = (unsigned char)pending[i - 1];
        if ((b & 0x80) == 0) break;
        if ((b & 0xC0) == 0xC0) {
            size_t need = 1;
            if ((b & 0xE0) == 0xC0) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if ((b & 0xF8) == 0xF0) need = 4;
            size_t have = n - (i - 1);
            if (have < need) cut = i - 1;
            break;
        }
    }
    std::string ready = pending.substr(0, cut);
    pending.erase(0, cut);
    return ready;
}

static inline bool send_all(nc_sock_t fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
#ifdef _WIN32
        int n = ::send(fd, data + off, (int)std::min<size_t>(len - off, 1u << 20), 0);
#elif defined(MSG_NOSIGNAL)
        ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
#else
        ssize_t n = ::send(fd, data + off, len - off, 0);
#endif
        if (n <= 0) return false;
        off += (size_t)n;
    }
    return true;
}

static inline bool send_str(nc_sock_t fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

static inline bool is_loopback_host(const std::string& host) {
    if (host == "localhost" || host == "::1") return true;
    if (host.empty() || host == "0.0.0.0") return false;
    in_addr ia{};
    if (::inet_pton(AF_INET, host.c_str(), &ia) == 1) {
        return (ntohl(ia.s_addr) >> 24) == 127u;
    }
    return false;
}

static inline bool is_loopback_origin(const std::string& origin) {
    if (origin.empty() || origin.size() > 256) return false;
    for (unsigned char c : origin) {
        if (c < 0x20 || c == 0x7F) return false; // reject CR/LF/control chars
    }
    static const char* const kPrefixes[] = {
        "http://localhost", "https://localhost",
        "http://127.0.0.1", "https://127.0.0.1",
        "http://[::1]",     "https://[::1]",
    };
    for (const char* pref : kPrefixes) {
        const size_t n = std::strlen(pref);
        if (origin.size() >= n && origin.compare(0, n, pref) == 0) {
            if (origin.size() == n) return true;
            const char next = origin[n];
            if (next == ':') {
                // Verify port digits only
                size_t i = n + 1;
                if (i >= origin.size()) return false;
                while (i < origin.size() && origin[i] >= '0' && origin[i] <= '9') ++i;
                return i == origin.size();
            }
        }
    }
    return false;
}

static inline std::string build_cors_headers(bool bind_loopback, const std::string& req_origin) {
    if (bind_loopback) {
        return "Access-Control-Allow-Origin: *\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
    }
    if (is_loopback_origin(req_origin)) {
        return "Access-Control-Allow-Origin: " + req_origin + "\r\n"
               "Vary: Origin\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
    }
    // Non-loopback bind: never emit wildcard Access-Control-Allow-Origin: *
    return "Vary: Origin\r\n";
}

static inline void send_json_response(nc_sock_t fd, int status_code, const char* status_text,
                                      const std::string& body, const std::string& cors_hdrs = "") {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << cors_hdrs
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

static inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

static constexpr size_t kMaxHttpHeaderBytes = 1024ULL * 1024ULL;          // 1 MiB
static constexpr size_t kMaxHttpBodyBytes   = 512ULL * 1024ULL * 1024ULL; // 512 MiB

enum class HttpReadStatus {
    Ok,
    Closed,
    BadRequest,
    PayloadTooLarge,
};

static inline HttpReadStatus read_http_request(nc_sock_t fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    std::vector<char> tmp(65536);
    size_t hdr_end = std::string::npos;
    size_t scan_from = 0;
    while (hdr_end == std::string::npos) {
#ifdef _WIN32
        int n = ::recv(fd, tmp.data(), (int)tmp.size(), 0);
#else
        ssize_t n = ::recv(fd, tmp.data(), tmp.size(), 0);
#endif
        if (n <= 0) return HttpReadStatus::Closed;
        buf.append(tmp.data(), (size_t)n);
        hdr_end = buf.find("\r\n\r\n", scan_from);
        if (hdr_end == std::string::npos) {
            if (buf.size() > kMaxHttpHeaderBytes) return HttpReadStatus::PayloadTooLarge;
            scan_from = (buf.size() >= 3) ? (buf.size() - 3) : 0;
        }
    }

    const std::string hdrs = buf.substr(0, hdr_end);
    size_t line_end = hdrs.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        iss >> req.method >> req.path;
        size_t q = req.path.find('?');
        if (q != std::string::npos) req.path.resize(q);
    }
    size_t pos = (line_end == std::string::npos) ? hdrs.size() : (line_end + 2);
    while (pos < hdrs.size()) {
        size_t nl = hdrs.find("\r\n", pos);
        std::string line = (nl == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? hdrs.size() : (nl + 2);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = to_lower_ascii(line.substr(0, colon));
            std::string v = line.substr(colon + 1);
            size_t b = v.find_first_not_of(" \t");
            v = (b == std::string::npos) ? "" : v.substr(b);
            req.headers[k] = v;
        }
    }

    const size_t init_off = hdr_end + 4;
    const size_t init_len = buf.size() - init_off;
    bool is_chunked = false;
    auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        is_chunked = true;
    }

    if (is_chunked) {
        // Streaming O(N) single-pass chunked decoder with 512 MiB cap and minimal buffering.
        std::string wire(buf.data() + init_off, init_len);
        std::string().swap(buf);
        size_t wpos = 0;
        req.body.clear();

        auto compact_wire = [&]() {
            if (wpos == wire.size()) {
                wire.clear();
                wpos = 0;
            } else if (wpos >= 65536) {
                wire.erase(0, wpos);
                wpos = 0;
            }
        };
        auto recv_more = [&]() -> bool {
#ifdef _WIN32
            int n = ::recv(fd, tmp.data(), (int)tmp.size(), 0);
#else
            ssize_t n = ::recv(fd, tmp.data(), tmp.size(), 0);
#endif
            if (n <= 0) return false;
            wire.append(tmp.data(), (size_t)n);
            return true;
        };

        for (;;) {
            size_t crlf = std::string::npos;
            size_t line_scan = wpos;
            while (crlf == std::string::npos) {
                crlf = wire.find("\r\n", line_scan);
                if (crlf != std::string::npos) break;
                if (wire.size() - wpos > 4096) return HttpReadStatus::BadRequest;
                line_scan = (wire.size() > wpos) ? (wire.size() - 1) : wpos;
                if (!recv_more()) return HttpReadStatus::Closed;
            }
            const char* hex_s = wire.data() + wpos;
            size_t hex_len = crlf - wpos;
            for (size_t i = 0; i < hex_len; ++i) {
                if (hex_s[i] == ';') { hex_len = i; break; }
            }
            while (hex_len > 0 && (hex_s[0] == ' ' || hex_s[0] == '\t')) { ++hex_s; --hex_len; }
            while (hex_len > 0 && (hex_s[hex_len - 1] == ' ' || hex_s[hex_len - 1] == '\t')) { --hex_len; }
            if (hex_len == 0) return HttpReadStatus::BadRequest;
            size_t sz = 0;
            for (size_t i = 0; i < hex_len; ++i) {
                char c = hex_s[i];
                unsigned d = 0;
                if (c >= '0' && c <= '9') d = (unsigned)(c - '0');
                else if (c >= 'a' && c <= 'f') d = (unsigned)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') d = (unsigned)(c - 'A' + 10);
                else return HttpReadStatus::BadRequest;
                if (sz > (kMaxHttpBodyBytes >> 4)) return HttpReadStatus::PayloadTooLarge;
                sz = (sz << 4) | d;
            }
            wpos = crlf + 2;
            compact_wire();

            if (sz == 0) {
                // Consume optional trailer lines through terminating empty line.
                for (;;) {
                    size_t tr = std::string::npos;
                    size_t tr_scan = wpos;
                    while (tr == std::string::npos) {
                        tr = wire.find("\r\n", tr_scan);
                        if (tr != std::string::npos) break;
                        if (wire.size() - wpos > 16384) return HttpReadStatus::BadRequest;
                        tr_scan = (wire.size() > wpos) ? (wire.size() - 1) : wpos;
                        if (!recv_more()) return HttpReadStatus::Ok;
                    }
                    const bool empty_line = (tr == wpos);
                    wpos = tr + 2;
                    compact_wire();
                    if (empty_line) return HttpReadStatus::Ok;
                }
            }

            if (sz > kMaxHttpBodyBytes || req.body.size() > kMaxHttpBodyBytes - sz) {
                return HttpReadStatus::PayloadTooLarge;
            }
            const size_t dst_off = req.body.size();
            req.body.resize(dst_off + sz);
            size_t got = 0;
            if (wpos < wire.size()) {
                const size_t take = std::min(sz, wire.size() - wpos);
                std::memcpy(&req.body[dst_off], wire.data() + wpos, take);
                wpos += take;
                got += take;
                compact_wire();
            }
            while (got < sz) {
                const size_t want = std::min<size_t>(65536, sz - got);
#ifdef _WIN32
                int n = ::recv(fd, &req.body[dst_off + got], (int)want, 0);
#else
                ssize_t n = ::recv(fd, &req.body[dst_off + got], want, 0);
#endif
                if (n <= 0) return HttpReadStatus::Closed;
                got += (size_t)n;
            }
            while (wire.size() - wpos < 2) {
                if (!recv_more()) return HttpReadStatus::Closed;
            }
            if (wire[wpos] != '\r' || wire[wpos + 1] != '\n') return HttpReadStatus::BadRequest;
            wpos += 2;
            compact_wire();
        }
    }

    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        const char* cs = cl_it->second.c_str();
        while (*cs == ' ' || *cs == '\t') ++cs;
        if (*cs == '\0' || *cs == '-') return HttpReadStatus::BadRequest;
        errno = 0;
        char* endp = nullptr;
        unsigned long long val = std::strtoull(cs, &endp, 10);
        if (endp == cs) return HttpReadStatus::BadRequest;
        while (*endp == ' ' || *endp == '\t') ++endp;
        if (*endp != '\0') return HttpReadStatus::BadRequest;
        if (errno == ERANGE || val > (unsigned long long)kMaxHttpBodyBytes) {
            return HttpReadStatus::PayloadTooLarge;
        }
        content_len = (size_t)val;
    }

    if (content_len == 0) {
        req.body.clear();
        return HttpReadStatus::Ok;
    }

    // Single exact-size allocation directly into req.body (zero reallocations, zero extra copy).
    req.body.resize(content_len);
    size_t got = std::min(init_len, content_len);
    if (got > 0) {
        std::memcpy(&req.body[0], buf.data() + init_off, got);
    }
    std::string().swap(buf);

    while (got < content_len) {
        const size_t want = std::min<size_t>(65536, content_len - got);
#ifdef _WIN32
        int n = ::recv(fd, &req.body[got], (int)want, 0);
#else
        ssize_t n = ::recv(fd, &req.body[got], want, 0);
#endif
        if (n <= 0) return HttpReadStatus::Closed;
        got += (size_t)n;
    }
    return HttpReadStatus::Ok;
}

// Decode base64 data URLs, hash bytes, and probe header-only vision token counts before placement (F1).
// Releases each base64 data URL immediately after decoding to minimize peak RAM during seat waits.
static inline bool prepare_request_images(const NcEngine& eng,
                                          std::vector<std::string>& image_urls,
                                          nc_sock_t cli,
                                          std::vector<NcImageMeta>& out_metas,
                                          int& out_http_status,
                                          std::string& err,
                                          const std::atomic<bool>* stop_flag = nullptr) {
    out_metas.clear();
    out_http_status = 200;
    if (image_urls.empty()) return true;
    if (!eng.has_mmproj()) {
        std::vector<std::string>().swap(image_urls);
        out_http_status = 400;
        err = "Images require --mmproj PATH";
        return false;
    }
    out_metas.reserve(image_urls.size());
    for (auto& url : image_urls) {
        if (stop_flag && stop_flag->load(std::memory_order_acquire)) {
            std::vector<std::string>().swap(image_urls);
            out_metas.clear();
            out_http_status = 503;
            err = "server shutting down";
            return false;
        }
        if (cli != NC_INVALID_SOCK && nc_sock_peer_closed(cli)) {
            std::vector<std::string>().swap(image_urls);
            out_metas.clear();
            out_http_status = 0;
            err = "client disconnected";
            return false;
        }
        std::vector<uint8_t> raw;
        const bool dec_ok = nc_decode_data_image_url(url, raw, err);
        std::string().swap(url);  // release base64 data URL immediately
        if (!dec_ok) {
            std::vector<std::string>().swap(image_urls);
            out_metas.clear();
            out_http_status = 400;
            return false;
        }
        int n_tokens = 0;
        if (!eng.probe_image_bytes(raw.data(), raw.size(), n_tokens, err)) {
            std::vector<std::string>().swap(image_urls);
            out_metas.clear();
            out_http_status = 400;
            return false;
        }
        NcImageMeta meta;
        meta.hash = nc_sha256(raw.data(), raw.size());
        meta.n_tokens = n_tokens;
        meta.raw_bytes = std::move(raw);
        out_metas.push_back(std::move(meta));
    }
    std::vector<std::string>().swap(image_urls);
    return true;
}

} // namespace http_detail


inline int run_openai_http_server_batched(NcEngine& eng,
                                          const TekkenTokenizer& tok,
                                          const NcEngineOpts& opts,
                                          const NcHttpServerConfig& scfg,
                                          NcSampleFn sample_fn,
                                          nc_sock_t srv,
                                          const std::string& model_id,
                                          bool bind_loopback) {
    using namespace http_detail;
    const auto& pl = eng.placement();
    const int n_slots = eng.num_slots();

    struct PrefillOp {
        bool is_image = false;
        std::vector<int> ids;
        std::shared_ptr<const NcEncodedImage> img;
        int img_off = 0;
        int len = 0;
        int off = 0;
        bool checkpoint_after = false;
    };

    struct HttpBatchJob {
        uint64_t req_id = 0;
        std::string comp_id;
        int64_t created_ts = 0;
        int64_t arrived_ms = 0;
        bool stream = false;
        std::vector<int> prompt_ids;
        std::vector<NcImageSpan> image_spans;
        int max_tokens = 2048;
        float temp = 0.0f;
        float top_p = 1.0f;
        float min_p = 0.005f;
        int top_k = 0;
        uint64_t seed = 42;
        std::vector<std::string> stop_seqs;
        std::string cors_hdrs;

        std::mutex mu;
        std::condition_variable cv;
        std::deque<int> out_tokens;
        // Ownership of `phase`, `encode_requested`, `encode_done`, and `image_spans`:
        //  1. Before admission (`slot < 0`, `!encode_requested`): connection thread owns `image_spans`
        //     only if it cancels under `mu` before admission; scheduler has not placed job in `active`.
        //  2. On admission into `EncodingImages`: scheduler sets `slot = s` under `mu`, then after
        //     `reuse_prefix_slot` re-checks `cancelled` under `mu` and atomically sets
        //     `encode_from_pos`, `encode_requested = true`, and `phase = EncodingImages`.
        //     While `encode_requested && !encode_done`, connection thread owns `image_spans` and
        //     scheduler skips slot `s` (never calls `finish_slot` except on server shutdown, which sets
        //     `done = true` under `mu` without touching `image_spans`).
        //  3. Leaving `EncodingImages`: ONLY the single code path in connection thread (either
        //     `cancel_job` before encoding starts, or completion of `nc_encode_needed_image_spans`)
        //     that flips `encode_done` from false to true under `mu` transitions `phase` from
        //     `EncodingImages` -> `Prefill` (and ONLY if `!done`, i.e. scheduler has not reclaimed it).
        //  4. Once `phase == Prefill` (`encode_done == true` or `!encode_requested`): scheduler
        //     exclusively owns `phase` (Prefill -> Decode) and reads `image_spans`.
        bool encode_requested = false;
        int encode_from_pos = 0;
        bool encode_done = false;
        bool encode_ok = false;
        int encode_http_status = 200;
        std::string encode_err;
        bool started_decode = false;
        bool done = false;
        bool failed = false;
        int fail_http_status = 500;
        std::string err_msg;
        std::atomic<bool> cancelled{false};

        int slot = -1;
        int cache_n = 0;
        int delta_n = 0;
        double pp_ms = 0.0;
        double tg_ms = 0.0;
        int gen_tokens = 0;
        double hit_pct = 0.0;
        double mtp_pct = 0.0;
        NcKvResidentStats kv_res_stats;

        // Phase is atomic so connection thread can perform the single EncodingImages -> Prefill
        // transition without altering the steady-state --pipeline 1 loop's has_prefill check.
        enum class Phase { EncodingImages, Prefill, Decode };
        std::atomic<Phase> phase{Phase::Prefill};
        std::vector<PrefillOp> prefill_ops;
        size_t op_idx = 0;
        std::mt19937_64 rng;
        int last_token = -1;
        NcThinkLimit think_limit;
        std::chrono::steady_clock::time_point t_pp0;
        std::chrono::steady_clock::time_point t_tg0;
    };

    struct Scheduler {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::shared_ptr<HttpBatchJob>> pending;
        std::atomic<uint64_t> req_counter{0};
        std::atomic<uint64_t> cancel_seq{0};
        std::atomic<int> busy_slots{0};
        std::atomic<bool> stop{false};
        std::mutex active_threads_mu;
        std::condition_variable active_threads_cv;
        int active_client_threads = 0;
        std::unordered_set<nc_sock_t> active_client_socks;  // guarded by active_threads_mu; erased before close
    } sched;

    NcImageCache img_cache;

    auto now_ms = []() -> int64_t {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    // Dedicated GPU scheduler thread: exclusively owns NcEngine + NcSlotRouter + NcSeatQueue.
    std::thread gpu_thread([&]() {
        BatchSamplePool sample_pool(n_slots);
        NcSlotRouter router(n_slots);
        NcSeatQueue seat_queue;
        std::unordered_map<uint64_t, std::shared_ptr<HttpBatchJob>> waiting_jobs;
        uint64_t seen_cancel_seq = 0;
        std::vector<std::shared_ptr<HttpBatchJob>> active((size_t)n_slots);
        const int step_chunk = std::max(1, eng.max_chunk());
        const int H = eng.config().dim;
        int prefill_rr = 0;

        auto finish_slot = [&](int s, bool failed, const std::string& err_msg) {
            auto job = active[(size_t)s];
            if (!job) return;
            if (!failed && job->gen_tokens > 0 && eng.slot_pos(s) >= 16) {
                eng.save_prefix_checkpoint_slot(s);
            }
            const auto& st = eng.stats();
            const double hit_pct = st.total_expert_lookups > 0
                ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
            const double mtp_pct = st.mtp_drafted > 0
                ? (100.0 * (double)st.mtp_accepted / (double)st.mtp_drafted) : 0.0;
            double tg_ms = 0.0;
            if (job->started_decode) {
                tg_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - job->t_tg0).count();
            }
            const NcKvResidentStats kv_rs = eng.kv_resident_stats(s);
            if (opts.kv_resident_stats && kv_rs.active) {
                nc_print_kv_resident_stats(kv_rs, "[nc-http]");
            }
            if (job->think_limit.triggered()) {
                std::fprintf(stderr, "[nc-http] #%llu think limit: take-back reminder at %s, reminder at %d, closed at %d, thinking %d\n",
                             (unsigned long long)job->req_id, job->think_limit.format_revisit_at().c_str(),
                             job->think_limit.nudge_at, job->think_limit.closed_at,
                             job->think_limit.last_thinking_tokens());
            }
            {
                std::lock_guard<std::mutex> lk(job->mu);
                job->tg_ms = tg_ms;
                job->hit_pct = hit_pct;
                job->mtp_pct = mtp_pct;
                job->kv_res_stats = kv_rs;
                job->failed = failed;
                if (failed) job->err_msg = err_msg;
                job->done = true;
            }
            job->cv.notify_all();
            const auto slot_toks = eng.slot_tokens(s);
            const bool aborted_before_first_turn =
                (failed || job->cancelled.load(std::memory_order_acquire)) &&
                job->gen_tokens == 0 &&
                NcSlotRouter::first_inst_end(slot_toks.data(), (int)slot_toks.size()) == 0;
            if (aborted_before_first_turn) {
                eng.reset_slot(s);
                router.clear_slot(s);
            } else {
                router.mark_idle(s, eng.slot_pos(s), slot_toks, now_ms());
                router.set_checkpoints(s, eng.slot_checkpoint_tokens(s));
            }
            active[(size_t)s].reset();
            sched.busy_slots.store(router.busy_count(), std::memory_order_release);
        };

        auto fail_unassigned = [](const std::shared_ptr<HttpBatchJob>& job, const std::string& msg) {
            {
                std::lock_guard<std::mutex> lk(job->mu);
                job->failed = true;
                job->err_msg = msg;
                job->done = true;
            }
            job->cv.notify_all();
        };

        struct PipeGroup {
            int buf = 0;
            std::vector<int> slots;
            std::vector<int> tok_in;
            std::vector<int> greedy_out;
            std::vector<std::vector<float>> logits_out;
            std::vector<std::vector<std::pair<float, int>>> cands_out;
            std::vector<NcBatchItem> items;
            bool active() const { return !slots.empty(); }
            void clear() { slots.clear(); tok_in.clear(); greedy_out.clear(); logits_out.clear(); cands_out.clear(); items.clear(); }
        };
        PipeGroup pipe_inflight;
        PipeGroup pipe_prev;
        int pipe_next_buf = 0;
        const int pipe_max_rows = std::max(1, eng.pipeline_max_rows());

        auto build_pipe_group = [&](const std::vector<int>& slots_vec, int buf, PipeGroup& out) {
            out.clear();
            out.buf = buf;
            out.slots = slots_vec;
            const size_t B = slots_vec.size();
            out.tok_in.resize(B);
            out.greedy_out.assign(B, 0);
            out.logits_out.resize(B);
            out.cands_out.resize(B);
            out.items.resize(B);
            for (size_t i = 0; i < B; ++i) {
                auto& job = active[(size_t)slots_vec[i]];
                out.tok_in[i] = job->last_token;
                out.items[i].slot = slots_vec[i];
                out.items[i].token_ids = &out.tok_in[i];
                out.items[i].count = 1;
                out.items[i].need_full_logits = (job->temp > 0.0f);
                out.items[i].out_last_logits = (job->temp > 0.0f) ? &out.logits_out[i] : nullptr;
                out.items[i].out_greedy_id = (job->temp <= 0.0f) ? &out.greedy_out[i] : nullptr;
                if (scfg.use_builtin_sampler && job->temp > 0.0f) {
                    out.items[i].sample_temp = job->temp;
                    out.items[i].sample_min_p = job->min_p;
                    out.items[i].out_filtered_cands = &out.cands_out[i];
                }
            }
        };

        auto collect_and_sample_group = [&](PipeGroup& pg,
                                            std::vector<int>& to_finish,
                                            std::vector<std::pair<int, std::string>>& to_fail) {
            if (!pg.active()) return;
            std::string cerr;
            if (!eng.pipeline_collect_logits(pg.items, pg.buf, cerr)) {
                for (int s : pg.slots) to_fail.push_back({s, cerr});
                pg.clear();
                return;
            }
            const size_t B = pg.slots.size();
            std::vector<int> sampled_tids(B, 0);
            std::vector<size_t> sample_indices;
            sample_indices.reserve(B);
            for (size_t i = 0; i < B; ++i) {
                auto& job = active[(size_t)pg.slots[i]];
                if (!job || job->cancelled.load(std::memory_order_acquire)) continue;
                if (job->temp > 0.0f) sample_indices.push_back(i);
                else sampled_tids[i] = pg.greedy_out[i];
            }
            if (!sample_indices.empty()) {
                sample_pool.run(sample_indices.size(), [&](size_t k) {
                    const size_t idx = sample_indices[k];
                    auto& job = active[(size_t)pg.slots[idx]];
                    if (scfg.use_builtin_sampler && !pg.cands_out[idx].empty()) {
                        const NcSamplingParams sp{job->temp, job->top_p, job->min_p, job->top_k};
                        sampled_tids[idx] = nc_sample_filtered_cands(pg.cands_out[idx], sp, job->rng);
                    } else {
                        sampled_tids[idx] = sample_fn(pg.logits_out[idx], job->temp, job->top_p, job->min_p, job->top_k, job->rng);
                    }
                });
            }
            for (size_t i = 0; i < B; ++i) {
                const int s = pg.slots[i];
                auto& job = active[(size_t)s];
                if (!job) continue;
                if (job->cancelled.load(std::memory_order_acquire)) {
                    to_finish.push_back(s);
                    continue;
                }
                const int tid = job->think_limit.next(sampled_tids[i]);
                const bool is_eos = (tid == TekkenTokenizer::ID_EOS);
                if (!is_eos) {
                    job->gen_tokens++;
                    job->last_token = tid;
                }
                {
                    std::lock_guard<std::mutex> lk(job->mu);
                    job->out_tokens.push_back(tid);
                }
                job->cv.notify_all();
                if (is_eos || job->gen_tokens >= job->max_tokens || eng.slot_pos(s) >= opts.max_ctx ||
                    job->cancelled.load(std::memory_order_acquire)) {
                    to_finish.push_back(s);
                }
            }
            pg.clear();
        };

        auto drain_pipeline = [&]() {
            while (pipe_inflight.active() || pipe_prev.active()) {
                std::vector<int> to_finish;
                std::vector<std::pair<int, std::string>> to_fail;
                bool s1_started = false;
                if (pipe_inflight.active()) {
                    std::string lerr;
                    if (!eng.pipeline_launch_stage1(pipe_inflight.items, pipe_inflight.buf, lerr)) {
                        for (int s : pipe_inflight.slots) to_fail.push_back({s, lerr});
                        pipe_inflight.clear();
                    } else {
                        s1_started = true;
                    }
                }
                if (pipe_prev.active()) {
                    collect_and_sample_group(pipe_prev, to_finish, to_fail);
                }
                if (s1_started) {
                    bool s0_ok = true, s1_ok = true;
                    std::string s0_err, s1_err;
                    eng.pipeline_wait_stages(s0_ok, s0_err, s1_ok, s1_err);
                    if (!s1_ok) {
                        for (int s : pipe_inflight.slots) to_fail.push_back({s, s1_err});
                        pipe_inflight.clear();
                    } else {
                        pipe_prev = std::move(pipe_inflight);
                        pipe_inflight.clear();
                    }
                }
                for (int s : to_finish) finish_slot(s, false, "");
                for (const auto& kv : to_fail) finish_slot(kv.first, true, kv.second);
            }
            pipe_next_buf = 0;
        };

        while (!sched.stop.load(std::memory_order_acquire)) {
            if (eng.pipeline_active() && (pipe_inflight.active() || pipe_prev.active())) {
                bool need_admit = false;
                if (router.idle_count() > 0) {
                    if (seat_queue.can_admit_now(router, now_ms())) {
                        need_admit = true;
                    } else {
                        std::lock_guard<std::mutex> lk(sched.mu);
                        need_admit = !sched.pending.empty();
                    }
                }
                bool has_prefill = false;
                for (int s = 0; s < n_slots; ++s) {
                    if (active[(size_t)s] && active[(size_t)s]->phase == HttpBatchJob::Phase::Prefill) {
                        has_prefill = true;
                        break;
                    }
                }
                if (need_admit || has_prefill) {
                    drain_pipeline();
                } else {
                    // Steady-state 2-stage pipeline tick: overlap Stage 1 (GPU1) with CPU sampling of pipe_prev + Stage 0 (GPU0)
                    std::vector<int> to_finish;
                    std::vector<std::pair<int, std::string>> to_fail;
                    bool s1_started = false;
                    if (pipe_inflight.active()) {
                        std::string lerr;
                        if (!eng.pipeline_launch_stage1(pipe_inflight.items, pipe_inflight.buf, lerr)) {
                            for (int s : pipe_inflight.slots) to_fail.push_back({s, lerr});
                            pipe_inflight.clear();
                        } else {
                            s1_started = true;
                        }
                    }
                    if (pipe_prev.active()) {
                        collect_and_sample_group(pipe_prev, to_finish, to_fail);
                    }
                    auto in_vec = [](const std::vector<int>& v, int x) {
                        return std::find(v.begin(), v.end(), x) != v.end();
                    };
                    auto in_fail = [&](int x) {
                        for (const auto& kv : to_fail) if (kv.first == x) return true;
                        return false;
                    };
                    std::vector<int> ready_slots;
                    for (int s = 0; s < n_slots; ++s) {
                        auto& job = active[(size_t)s];
                        if (!job || job->phase != HttpBatchJob::Phase::Decode) continue;
                        if (in_vec(pipe_inflight.slots, s) || in_vec(to_finish, s) || in_fail(s)) continue;
                        if (job->cancelled.load(std::memory_order_acquire) ||
                            job->gen_tokens >= job->max_tokens || eng.slot_pos(s) >= opts.max_ctx) {
                            to_finish.push_back(s);
                            continue;
                        }
                        ready_slots.push_back(s);
                    }
                    // Rebalance smoothly without starving anyone: if ready exceeds inflight by >=2,
                    // defer half the surplus by 1 tick so it joins the smaller group next tick.
                    if (s1_started && (int)ready_slots.size() >= (int)pipe_inflight.slots.size() + 2) {
                        const int move_n = ((int)ready_slots.size() - (int)pipe_inflight.slots.size()) / 2;
                        ready_slots.resize(ready_slots.size() - (size_t)move_n);
                    }
                    if ((int)ready_slots.size() > pipe_max_rows) {
                        ready_slots.resize((size_t)pipe_max_rows);
                    }

                    PipeGroup next_pg;
                    bool s0_started = false;
                    if (s1_started && !ready_slots.empty()) {
                        build_pipe_group(ready_slots, pipe_next_buf, next_pg);
                        std::string p0err;
                        if (!eng.pipeline_launch_stage0(next_pg.items, pipe_next_buf, p0err)) {
                            for (int s : next_pg.slots) to_fail.push_back({s, p0err});
                            next_pg.clear();
                        } else {
                            s0_started = true;
                        }
                    }

                    bool s0_ok = true, s1_ok = true;
                    std::string s0_err, s1_err;
                    if (s0_started || s1_started) {
                        eng.pipeline_wait_stages(s0_ok, s0_err, s1_ok, s1_err);
                    }
                    if (s1_started) {
                        if (!s1_ok) {
                            for (int s : pipe_inflight.slots) to_fail.push_back({s, s1_err});
                            pipe_inflight.clear();
                        } else {
                            pipe_prev = std::move(pipe_inflight);
                            pipe_inflight.clear();
                        }
                    }
                    if (s0_started) {
                        if (!s0_ok) {
                            for (int s : next_pg.slots) to_fail.push_back({s, s0_err});
                            next_pg.clear();
                        } else {
                            pipe_inflight = std::move(next_pg);
                            pipe_next_buf = 1 - pipe_next_buf;
                        }
                    }
                    for (int s : to_finish) finish_slot(s, false, "");
                    for (const auto& kv : to_fail) finish_slot(kv.first, true, kv.second);
                    continue;
                }
            }

            // 1. Release any slots whose HTTP client disconnected or hit a stop condition.
            //    Skip EncodingImages slots until the connection thread finishes its single handoff to Prefill.
            for (int s = 0; s < n_slots; ++s) {
                if (active[(size_t)s] &&
                    active[(size_t)s]->phase.load(std::memory_order_acquire) != HttpBatchJob::Phase::EncodingImages &&
                    active[(size_t)s]->cancelled.load(std::memory_order_acquire)) {
                    finish_slot(s, false, "");
                }
            }

            // 2. Drain newly arrived jobs into the seat queue, drop cancelled waiters,
            //    and admit eligible requests into idle slots via NcSlotRouter + NcSeatQueue.
            {
                std::lock_guard<std::mutex> lk(sched.mu);
                while (!sched.pending.empty()) {
                    auto j = std::move(sched.pending.front());
                    sched.pending.pop_front();
                    if (j->cancelled.load(std::memory_order_acquire)) continue;
                    const uint64_t jid = j->req_id;
                    seat_queue.enqueue(jid, j->prompt_ids.data(), (int)j->prompt_ids.size(),
                                       j->arrived_ms, &j->cancelled);
                    waiting_jobs.emplace(jid, std::move(j));
                }
            }
            for (auto it = waiting_jobs.begin(); it != waiting_jobs.end(); ) {
                if (it->second->cancelled.load(std::memory_order_acquire)) {
                    seat_queue.cancel(it->first);
                    it = waiting_jobs.erase(it);
                } else {
                    ++it;
                }
            }

            auto build_job_prefill_ops = [&](const std::shared_ptr<HttpBatchJob>& job, int cache_n) {
                job->prefill_ops.clear();
                job->op_idx = 0;
                const int split_pos = nc_prefix_split_pos(
                    job->prompt_ids.data(), (int)job->prompt_ids.size(), cache_n,
                    TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END,
                    TekkenTokenizer::ID_TOOL_RESULTS_END);
                const auto slices = nc_build_prefill_slices(
                    (int)job->prompt_ids.size(), job->image_spans, cache_n, split_pos);
                job->prefill_ops.reserve(slices.size());
                for (const auto& slc : slices) {
                    PrefillOp op;
                    op.is_image = slc.is_image;
                    op.ids.assign(job->prompt_ids.begin() + slc.start_pos,
                                  job->prompt_ids.begin() + slc.start_pos + slc.len);
                    op.img = slc.img;
                    op.img_off = slc.img_off;
                    op.len = slc.len;
                    op.checkpoint_after = slc.checkpoint_after;
                    job->prefill_ops.push_back(std::move(op));
                }
            };

            while (router.idle_count() > 0 && !seat_queue.empty()) {
                const int64_t t_now = now_ms();
                NcSeatAdmission adm = seat_queue.admit_next(router, t_now);
                if (!adm.admitted) break;

                auto wit = waiting_jobs.find(adm.req_id);
                if (wit == waiting_jobs.end()) continue;
                auto job = std::move(wit->second);
                waiting_jobs.erase(wit);

                const int s = adm.decision.slot_id;
                bool already_cancelled = false;
                {
                    std::lock_guard<std::mutex> jlk(job->mu);
                    if (job->cancelled.load(std::memory_order_acquire)) {
                        already_cancelled = true;
                    } else {
                        job->slot = s;  // claim slot before inspecting image_spans
                    }
                }
                if (already_cancelled) continue;

                if (adm.was_deferred) {
                    std::fprintf(stderr, "[nc-http] #%llu waited %.2fs for slot %d (reason=%s)\n",
                                 (unsigned long long)job->req_id, (double)adm.waited_ms / 1000.0, s,
                                 nc_route_reason_name(adm.decision.reason));
                    std::fflush(stderr);
                }

                router.mark_busy(s, t_now);
                sched.busy_slots.store(router.busy_count(), std::memory_order_release);

                std::string err;
                const int cache_n = eng.reuse_prefix_slot(
                    s, job->prompt_ids.data(), (int)job->prompt_ids.size(), err);
                if (cache_n < 0) {
                    router.mark_idle(s, eng.slot_pos(s), eng.slot_tokens(s), now_ms());
                    router.set_checkpoints(s, eng.slot_checkpoint_tokens(s));
                    sched.busy_slots.store(router.busy_count(), std::memory_order_release);
                    fail_unassigned(job, err);
                    continue;
                }

                std::fprintf(stderr, "[nc-http] #%llu -> slot %d (reused %d/%zu tokens, reason=%s)\n",
                             (unsigned long long)job->req_id, s, cache_n, job->prompt_ids.size(),
                             nc_route_reason_name(adm.decision.reason));
                std::fflush(stderr);

                eng.reset_kv_resident_stats(s);
                {
                    std::lock_guard<std::mutex> jlk(job->mu);
                    job->slot = s;
                    job->cache_n = cache_n;
                    job->delta_n = (int)job->prompt_ids.size() - cache_n;
                }
                job->rng.seed(job->seed);
                job->t_pp0 = std::chrono::steady_clock::now();

                if (nc_has_unencoded_image_spans(job->image_spans, cache_n)) {
                    // F1 / B2: hold slot `s` while the connection thread fetches/encodes only images >= cache_n;
                    // re-check `cancelled` under `job->mu` right when arming EncodingImages so a client that
                    // disconnected during `reuse_prefix_slot` can never leave slot `s` leaked in EncodingImages.
                    bool cancelled_during_reuse = false;
                    job->prefill_ops.clear();
                    job->op_idx = 0;
                    {
                        std::lock_guard<std::mutex> jlk(job->mu);
                        if (job->cancelled.load(std::memory_order_acquire)) {
                            cancelled_during_reuse = true;
                            job->done = true;
                        } else {
                            job->encode_from_pos = cache_n;
                            job->encode_requested = true;
                            job->phase.store(HttpBatchJob::Phase::EncodingImages, std::memory_order_release);
                        }
                    }
                    if (cancelled_during_reuse) {
                        const auto slot_toks = eng.slot_tokens(s);
                        if (NcSlotRouter::first_inst_end(slot_toks.data(), (int)slot_toks.size()) == 0) {
                            eng.reset_slot(s);
                            router.clear_slot(s);
                        } else {
                            router.mark_idle(s, eng.slot_pos(s), slot_toks, now_ms());
                            router.set_checkpoints(s, eng.slot_checkpoint_tokens(s));
                        }
                        sched.busy_slots.store(router.busy_count(), std::memory_order_release);
                        job->cv.notify_all();
                        continue;
                    }
                    active[(size_t)s] = job;
                    job->cv.notify_all();
                } else {
                    nc_release_span_raw_bytes(job->image_spans);
                    build_job_prefill_ops(job, cache_n);
                    job->phase.store(HttpBatchJob::Phase::Prefill, std::memory_order_release);
                    active[(size_t)s] = job;
                }
            }

            // 3. Sleep without spinning when no slot has GPU work (Prefill or Decode);
            //    wake on arrival, cancel, lazy image-encode completion, or seat timer.
            bool any_gpu_work = false;
            for (int s = 0; s < n_slots; ++s) {
                if (active[(size_t)s] &&
                    active[(size_t)s]->phase.load(std::memory_order_acquire) != HttpBatchJob::Phase::EncodingImages) {
                    any_gpu_work = true;
                    break;
                }
            }
            eng.save_expert_profile(60.0);
            if (!any_gpu_work) {
                int64_t sleep_ms = 50;
                if (!seat_queue.empty()) {
                    const int64_t wake_ms = seat_queue.next_wakeup_ms(router, now_ms());
                    if (wake_ms == 0) continue;
                    sleep_ms = (wake_ms > 0) ? wake_ms : 50;
                }
                std::unique_lock<std::mutex> lk(sched.mu);
                sched.cv.wait_for(lk, std::chrono::milliseconds(sleep_ms), [&]() {
                    return !sched.pending.empty() || sched.stop.load(std::memory_order_acquire) ||
                           sched.cancel_seq.load(std::memory_order_acquire) != seen_cancel_seq;
                });
                seen_cancel_seq = sched.cancel_seq.load(std::memory_order_acquire);
                continue;
            }

            // 4. Interleaved chunked prefill: run at most ONE chunk for one prefilling slot per tick
            //    so active decoding slots never stall longer than one chunk.
            int pf_slot = -1;
            for (int k = 0; k < n_slots; ++k) {
                int s = (prefill_rr + k) % n_slots;
                if (active[(size_t)s] &&
                    active[(size_t)s]->phase.load(std::memory_order_acquire) == HttpBatchJob::Phase::Prefill) {
                    pf_slot = s;
                    prefill_rr = (s + 1) % n_slots;
                    break;
                }
            }
            if (pf_slot >= 0) {
                auto job = active[(size_t)pf_slot];
                if (job->cancelled.load(std::memory_order_acquire)) {
                    finish_slot(pf_slot, false, "");
                } else {
                    bool enc_failed = false;
                    int enc_status = 500;
                    std::string enc_err;
                    bool need_build_ops = false;
                    int job_cache_n = 0;
                    {
                        std::lock_guard<std::mutex> jlk(job->mu);
                        job_cache_n = job->cache_n;
                        if (job->encode_requested) {
                            if (!job->encode_ok) {
                                enc_failed = true;
                                enc_status = job->encode_http_status;
                                enc_err = job->encode_err;
                            } else if (job->prefill_ops.empty()) {
                                need_build_ops = true;
                            }
                        }
                    }
                    if (enc_failed) {
                        {
                            std::lock_guard<std::mutex> jlk(job->mu);
                            job->fail_http_status = enc_status;
                        }
                        finish_slot(pf_slot, true, enc_err);
                    } else {
                        if (need_build_ops) {
                            build_job_prefill_ops(job, job_cache_n);
                            job->t_pp0 = std::chrono::steady_clock::now();
                        }
                        if (job->op_idx < job->prefill_ops.size()) {
                            auto& op = job->prefill_ops[job->op_idx];
                            int pf_step = step_chunk;
                            bool pf_relay = false;  // two cards, one call for several pieces
                            if (eng.pipeline_active()) {
                                bool any_decoding = false, any_other = !seat_queue.empty();
                                for (int s = 0; s < n_slots; ++s) {
                                    if (active[(size_t)s] &&
                                        active[(size_t)s]->phase.load(std::memory_order_acquire) == HttpBatchJob::Phase::Decode) {
                                        any_decoding = true;
                                        break;
                                    }
                                    if (s != pf_slot && active[(size_t)s]) any_other = true;
                                }
                                if (!any_decoding) {
                                    const int pf_piece = eng.pipeline_prefill_piece();
                                    if (pf_piece > 0) pf_step = std::max(step_chunk, std::min(7, std::max(2, 7168 / pf_piece)) * pf_piece);
                                    // Alone: one call for the whole text, so the two cards run empty only once.
                                    pf_relay = pf_piece > 0;
                                    if (pf_relay && !any_other) pf_step = op.len;
                                }
                            }
                            int chunk = std::min(op.len - op.off, pf_step);
                            bool is_last_chunk_of_op = (op.off + chunk == op.len);
                            const bool is_final_op = (job->op_idx + 1 == job->prefill_ops.size());
                            bool is_final = is_last_chunk_of_op && is_final_op;
                            const int pf_pos0 = eng.slot_pos(pf_slot);
                            const std::mt19937_64 rng0 = job->rng;
                            if (pf_relay) {
                                // A new request, a cancel or a shutdown ends the call at the next piece.
                                eng.set_prefill_yield([&]() {
                                    if (job->cancelled.load(std::memory_order_acquire) ||
                                        sched.stop.load(std::memory_order_acquire)) return true;
                                    std::lock_guard<std::mutex> lk(sched.mu);
                                    return !sched.pending.empty();
                                });
                            }

                            std::string err;
                            int next_id = 0;
                            bool ok = false;
                            if (op.is_image) {
                                std::vector<float> logits;
                                const bool want_logits = is_final && (job->temp > 0.0f);
                                ok = eng.forward_embeddings_bf16_slot(
                                    pf_slot,
                                    op.img->emb_bf16.data() + (size_t)(op.img_off + op.off) * (size_t)H,
                                    chunk, want_logits, want_logits ? &logits : nullptr,
                                    is_final ? &next_id : nullptr, err,
                                    op.ids.data() + op.off);
                                if (ok && want_logits) {
                                    next_id = sample_fn(logits, job->temp, job->top_p, job->min_p, job->top_k, job->rng);
                                }
                            } else if (is_final) {
                                ok = eng.forward_and_sample_slot(
                                    pf_slot, op.ids.data() + op.off, chunk,
                                    job->temp, job->top_p, job->min_p, job->top_k, job->rng(), &next_id, err);
                            } else {
                                ok = eng.forward_tokens_slot(
                                    pf_slot, op.ids.data() + op.off, chunk, false, nullptr, nullptr, err);
                            }
                            if (pf_relay) {
                                eng.set_prefill_yield({});
                                const int got = eng.slot_pos(pf_slot) - pf_pos0;
                                if (ok && got < chunk) {
                                    chunk = got;
                                    is_last_chunk_of_op = is_final = false;
                                    job->rng = rng0;  // the token drawn there is void; keep seeded answers repeatable
                                }
                            }

                            if (!ok) {
                                finish_slot(pf_slot, true, err);
                            } else {
                                op.off += chunk;
                                if (is_last_chunk_of_op) {
                                    if (op.checkpoint_after && eng.slot_pos(pf_slot) >= 16) {
                                        eng.save_prefix_checkpoint_slot(pf_slot);
                                    }
                                    job->op_idx++;
                                }
                                if (is_final) {
                                    const double pp_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - job->t_pp0).count();
                                    if (eng.slot_pos(pf_slot) >= 16) {
                                        eng.save_prefix_checkpoint_slot(pf_slot);
                                    }
                                    job->t_tg0 = std::chrono::steady_clock::now();
                                    job->phase.store(HttpBatchJob::Phase::Decode, std::memory_order_release);
                                    next_id = job->think_limit.next(next_id);
                                    job->last_token = next_id;
                                    const bool is_eos = (next_id == TekkenTokenizer::ID_EOS);
                                    if (!is_eos) job->gen_tokens++;
                                    {
                                        std::lock_guard<std::mutex> lk(job->mu);
                                        job->pp_ms = pp_ms;
                                        job->started_decode = true;
                                        job->out_tokens.push_back(next_id);
                                    }
                                    job->cv.notify_all();
                                    if (is_eos || job->gen_tokens >= job->max_tokens || eng.slot_pos(pf_slot) >= opts.max_ctx) {
                                        finish_slot(pf_slot, false, "");
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 5. Batched decode across all active decoding slots in ONE forward pass.
            std::vector<int> mtp_slots;
            std::vector<int> plain_slots;
            for (int s = 0; s < n_slots; ++s) {
                auto& job = active[(size_t)s];
                if (!job || job->phase != HttpBatchJob::Phase::Decode) continue;
                if (job->cancelled.load(std::memory_order_acquire)) {
                    finish_slot(s, false, "");
                    continue;
                }
                if (job->gen_tokens >= job->max_tokens || eng.slot_pos(s) >= opts.max_ctx) {
                    finish_slot(s, false, "");
                    continue;
                }
                const bool use_mtp = (pl.mtp_loaded || opts.lookup_min_match > 0) &&
                                     (job->temp <= 0.0f || opts.mtp_sample);
                if (use_mtp) mtp_slots.push_back(s);
                else plain_slots.push_back(s);
            }

            if (!mtp_slots.empty()) {
                std::vector<NcMtpBatchSlot> mb(mtp_slots.size());
                std::vector<NcSamplingParams> sps(mtp_slots.size());
                std::vector<NcEmitFilter> filters(mtp_slots.size());
                for (size_t i = 0; i < mtp_slots.size(); ++i) {
                    auto& job = active[(size_t)mtp_slots[i]];
                    mb[i].slot = mtp_slots[i];
                    mb[i].last_token = job->last_token;
                    mb[i].depth = opts.mtp_depth;
                    filters[i].fn = [lim = &job->think_limit](int tid) { return lim->next(tid); };
                    filters[i].stop_id = TekkenTokenizer::ID_EOS;
                    filters[i].left = job->max_tokens - job->gen_tokens;
                    mb[i].filter = &filters[i];
                    if (job->temp > 0.0f) {
                        sps[i] = NcSamplingParams{job->temp, job->top_p, job->min_p, job->top_k};
                        mb[i].sp = &sps[i];
                        mb[i].rng = &job->rng;
                    }
                }
                std::string err;
                if (!eng.step_mtp_batch(mb, err)) {
                    for (int s : mtp_slots) finish_slot(s, true, err);
                } else {
                    for (size_t i = 0; i < mtp_slots.size(); ++i) {
                        const int s = mtp_slots[i];
                        auto& job = active[(size_t)s];
                        bool slot_done = false;
                        {
                            std::lock_guard<std::mutex> lk(job->mu);
                            for (int tid : mb[i].out_tokens) {
                                job->out_tokens.push_back(tid);
                                if (tid == TekkenTokenizer::ID_EOS) {
                                    slot_done = true;
                                    break;
                                }
                                job->gen_tokens++;
                                job->last_token = tid;
                                if (job->gen_tokens >= job->max_tokens || eng.slot_pos(s) >= opts.max_ctx) {
                                    slot_done = true;
                                    break;
                                }
                            }
                        }
                        job->cv.notify_all();
                        if (slot_done || job->cancelled.load(std::memory_order_acquire)) {
                            finish_slot(s, false, "");
                        }
                    }
                }
            }

            bool pipe_can_prime = eng.pipeline_active() && plain_slots.size() >= 2;
            if (pipe_can_prime) {
                for (int s = 0; s < n_slots; ++s) {
                    if (active[(size_t)s] && active[(size_t)s]->phase == HttpBatchJob::Phase::Prefill) {
                        pipe_can_prime = false;
                        break;
                    }
                }
                if (pipe_can_prime && router.idle_count() > 0) {
                    if (seat_queue.can_admit_now(router, now_ms())) {
                        pipe_can_prime = false;
                    } else {
                        std::lock_guard<std::mutex> lk(sched.mu);
                        if (!sched.pending.empty()) pipe_can_prime = false;
                    }
                }
            }

            if (!plain_slots.empty() && pipe_can_prime) {
                const size_t nA = std::min((plain_slots.size() + 1) / 2, (size_t)pipe_max_rows);
                std::vector<int> grpA(plain_slots.begin(), plain_slots.begin() + static_cast<std::ptrdiff_t>(nA));
                PipeGroup next_pg;
                build_pipe_group(grpA, 0, next_pg);
                std::string p0err;
                if (!eng.pipeline_launch_stage0(next_pg.items, 0, p0err)) {
                    for (int s : next_pg.slots) finish_slot(s, true, p0err);
                } else {
                    bool s0_ok = true, s1_ok = true;
                    std::string s0_err, s1_err;
                    eng.pipeline_wait_stages(s0_ok, s0_err, s1_ok, s1_err);
                    if (!s0_ok) {
                        for (int s : next_pg.slots) finish_slot(s, true, s0_err);
                    } else {
                        pipe_inflight = std::move(next_pg);
                        pipe_next_buf = 1;
                    }
                }
            } else if (!plain_slots.empty()) {
                if (eng.pipeline_active() && plain_slots.size() < 2) {
                    eng.pipeline_note_fallback_once("<2 active chats");
                }
                const size_t B = plain_slots.size();
                std::vector<int> tok_in(B);
                std::vector<int> greedy_out(B, 0);
                std::vector<std::vector<float>> logits_out(B);
                std::vector<std::vector<std::pair<float, int>>> cands_out(B);
                std::vector<NcBatchItem> items(B);
                for (size_t i = 0; i < B; ++i) {
                    auto& job = active[(size_t)plain_slots[i]];
                    tok_in[i] = job->last_token;
                    items[i].slot = plain_slots[i];
                    items[i].token_ids = &tok_in[i];
                    items[i].count = 1;
                    items[i].need_full_logits = (job->temp > 0.0f);
                    items[i].out_last_logits = (job->temp > 0.0f) ? &logits_out[i] : nullptr;
                    items[i].out_greedy_id = (job->temp <= 0.0f) ? &greedy_out[i] : nullptr;
                    if (scfg.use_builtin_sampler && job->temp > 0.0f) {
                        items[i].sample_temp = job->temp;
                        items[i].sample_min_p = job->min_p;
                        items[i].out_filtered_cands = &cands_out[i];
                    }
                }
                std::string err;
                if (!eng.forward_batch(items, err)) {
                    for (int s : plain_slots) finish_slot(s, true, err);
                } else {
                    std::vector<int> sampled_tids(B, 0);
                    std::vector<size_t> sample_indices;
                    sample_indices.reserve(B);
                    for (size_t i = 0; i < B; ++i) {
                        auto& job = active[(size_t)plain_slots[i]];
                        if (job->temp > 0.0f) sample_indices.push_back(i);
                        else sampled_tids[i] = greedy_out[i];
                    }
                    if (!sample_indices.empty()) {
                        sample_pool.run(sample_indices.size(), [&](size_t k) {
                            const size_t idx = sample_indices[k];
                            auto& job = active[(size_t)plain_slots[idx]];
                            if (scfg.use_builtin_sampler && !cands_out[idx].empty()) {
                                const NcSamplingParams sp{job->temp, job->top_p, job->min_p, job->top_k};
                                sampled_tids[idx] = nc_sample_filtered_cands(cands_out[idx], sp, job->rng);
                            } else {
                                sampled_tids[idx] = sample_fn(logits_out[idx], job->temp, job->top_p, job->min_p, job->top_k, job->rng);
                            }
                        });
                    }
                    for (size_t i = 0; i < B; ++i) {
                        const int s = plain_slots[i];
                        auto& job = active[(size_t)s];
                        const int tid = job->think_limit.next(sampled_tids[i]);
                        const bool is_eos = (tid == TekkenTokenizer::ID_EOS);
                        if (!is_eos) {
                            job->gen_tokens++;
                            job->last_token = tid;
                        }
                        {
                            std::lock_guard<std::mutex> lk(job->mu);
                            job->out_tokens.push_back(tid);
                        }
                        job->cv.notify_all();
                        if (is_eos || job->gen_tokens >= job->max_tokens || eng.slot_pos(s) >= opts.max_ctx ||
                            job->cancelled.load(std::memory_order_acquire)) {
                            finish_slot(s, false, "");
                        }
                    }
                }
            }
        }
        drain_pipeline();
        // B4: fail all remaining active, waiting, and pending jobs so client threads wake and exit cleanly.
        for (int s = 0; s < n_slots; ++s) {
            if (active[(size_t)s]) finish_slot(s, true, "server shutting down");
        }
        for (auto& kv : waiting_jobs) {
            fail_unassigned(kv.second, "server shutting down");
        }
        waiting_jobs.clear();
        seat_queue.clear();
        {
            std::lock_guard<std::mutex> lk(sched.mu);
            while (!sched.pending.empty()) {
                auto j = std::move(sched.pending.front());
                sched.pending.pop_front();
                fail_unassigned(j, "server shutting down");
            }
        }
    });

    auto handle_client = [&](nc_sock_t cli) {
        // B1: unregister `cli` under `active_threads_mu` BEFORE closing it so shutdown can never
        // call `::shutdown` on an FD/SOCKET number that was already closed and reused by the OS.
        struct ClientThreadGuard {
            Scheduler& s;
            nc_sock_t fd;
            ~ClientThreadGuard() {
                {
                    std::lock_guard<std::mutex> lk(s.active_threads_mu);
                    s.active_client_socks.erase(fd);
                }
                nc_close_sock(fd);
                // Count down and notify under the lock: once the count is 0 the server may destroy `s`.
                std::lock_guard<std::mutex> lk(s.active_threads_mu);
                if (--s.active_client_threads == 0) s.active_threads_cv.notify_all();
            }
        } thread_guard{sched, cli};

        int nodelay = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
        nc_enable_tcp_keepalive(cli);
#ifdef _WIN32
        DWORD rcv_to = 30000;
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
#else
        timeval rcv_to{30, 0};
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &rcv_to, sizeof(rcv_to));
#endif

        HttpRequest req;
        const HttpReadStatus rd_st = read_http_request(cli, req);
        if (rd_st != HttpReadStatus::Ok) {
            std::string req_origin;
            if (auto oit = req.headers.find("origin"); oit != req.headers.end()) req_origin = oit->second;
            const std::string err_cors = build_cors_headers(bind_loopback, req_origin);
            if (rd_st == HttpReadStatus::PayloadTooLarge) {
                send_json_response(cli, 413, "Payload Too Large",
                    "{\"error\":{\"message\":\"Request body exceeds 512 MiB limit\",\"type\":\"invalid_request_error\"}}", err_cors);
            } else if (rd_st == HttpReadStatus::BadRequest) {
                send_json_response(cli, 400, "Bad Request",
                    "{\"error\":{\"message\":\"Malformed HTTP request\",\"type\":\"invalid_request_error\"}}", err_cors);
            }
            return;
        }

        std::string req_origin;
        if (auto oit = req.headers.find("origin"); oit != req.headers.end()) req_origin = oit->second;
        const std::string cors_hdrs = build_cors_headers(bind_loopback, req_origin);

        if (req.method == "OPTIONS") {
            std::string resp =
                "HTTP/1.1 204 No Content\r\n" +
                cors_hdrs +
                "Content-Length: 0\r\nConnection: close\r\n\r\n";
            send_str(cli, resp);
            return;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"arch\":\"nemochonk\",\"model\":\"" << json_escape(model_id)
                << "\",\"gpus\":" << pl.num_gpus
                << ",\"peer_device\":" << opts.peer_device
                << ",\"peer_direct\":" << opts.peer_direct_signal
                << ",\"mtp\":" << (pl.mtp_loaded ? "true" : "false")
                << ",\"mtp_depth\":" << opts.mtp_depth
                << ",\"max_ctx\":" << opts.max_ctx
                << ",\"max_slots\":" << n_slots
                << ",\"busy_slots\":" << sched.busy_slots.load(std::memory_order_acquire)
                << ",\"vram_experts\":" << pl.total_vram_experts
                << ",\"total_experts\":" << pl.total_moe_experts
                << ",\"requests_served\":" << sched.req_counter.load(std::memory_order_acquire) << "}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            return;
        }

        if (req.method == "GET" && req.path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << opts.max_ctx
                << "},\"total_slots\":" << n_slots << ",\"arch\":\"nemochonk\",\"model_path\":\""
                << json_escape(model_id) << "\"}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            return;
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(model_id)
                << "\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"strata-nemochonk\"}]}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            return;
        }

        if (req.method != "POST" || (req.path != "/v1/chat/completions" && req.path != "/chat/completions")) {
            send_json_response(cli, 404, "Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"not_found\"}}", cors_hdrs);
            return;
        }

        JVal jreq;
        {
            JParser parser{req.body, 0};
            const bool parsed = parser.parse_value(jreq) && jreq.type == JVal::Obj;
            std::string().swap(req.body);  // release raw HTTP body immediately after JSON parse
            if (!parsed) {
                send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
                return;
            }
        }

        JVal* jmsgs = jreq.get_mut("messages");
        if (!jmsgs || jmsgs->type != JVal::Arr || jmsgs->arr.empty()) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            return;
        }
        if (const JVal* jrf = jreq.get("response_format"); jrf && jrf->type != JVal::Null) {
            const bool is_text = (jrf->type == JVal::Obj && jrf->get("type") && jrf->get("type")->as_str() == "text");
            if (!is_text) {
                send_json_response(cli, 400, "Bad Request",
                    "{\"error\":{\"message\":\"response_format is not supported by standalone --port; use serve.server for structured outputs\",\"type\":\"invalid_request_error\"}}",
                    cors_hdrs);
                return;
            }
        }

        auto job = std::make_shared<HttpBatchJob>();
        std::vector<TekkenTokenizer::ChatMessage> msgs;
        std::vector<std::string> image_urls;
        parse_openai_chat_messages(*jmsgs, msgs, image_urls);

        std::string tools_json;
        const JVal* jtc_choice = jreq.get("tool_choice");
        const bool tools_disabled = (jtc_choice && jtc_choice->type == JVal::Str && jtc_choice->s == "none");
        if (!tools_disabled) {
            if (const auto* jtools = jreq.get("tools"); jtools && jtools->type == JVal::Arr && !jtools->arr.empty()) {
                tools_json = jtools->dump();
            }
        }

        job->stream = jreq.get("stream") ? jreq.get("stream")->as_bool(false) : false;
        job->max_tokens = scfg.default_max_tokens;
        if (const auto* mt = jreq.get("max_completion_tokens")) job->max_tokens = mt->as_int(job->max_tokens);
        else if (const auto* mt2 = jreq.get("max_tokens")) job->max_tokens = mt2->as_int(job->max_tokens);
        if (job->max_tokens < 1) job->max_tokens = 1;

        job->temp = jreq.get("temperature") ? (float)jreq.get("temperature")->as_num(scfg.default_temp) : scfg.default_temp;
        job->top_p = jreq.get("top_p") ? (float)jreq.get("top_p")->as_num(scfg.default_top_p) : scfg.default_top_p;
        job->min_p = jreq.get("min_p") ? (float)jreq.get("min_p")->as_num(scfg.default_min_p) : scfg.default_min_p;
        job->top_k = jreq.get("top_k") ? jreq.get("top_k")->as_int(scfg.default_top_k) : scfg.default_top_k;
        job->seed = jreq.get("seed") ? (uint64_t)std::llround(jreq.get("seed")->as_num((double)scfg.default_seed)) : scfg.default_seed;

        std::string reasoning_effort = scfg.default_reasoning_effort;
        if (const auto* re = jreq.get("reasoning_effort")) reasoning_effort = re->as_str(reasoning_effort);
        if (const auto* ctk = jreq.get("chat_template_kwargs")) {
            if (const auto* et = ctk->get("enable_thinking")) {
                if (et->type == JVal::Bool && !et->b) reasoning_effort = "none";
            }
            if (const auto* re2 = ctk->get("reasoning_effort")) reasoning_effort = re2->as_str(reasoning_effort);
        }

        int think_budget = scfg.think_budget;
        bool req_disable_think_limit = false;
        if (const auto* tb = jreq.get("reasoning_budget_tokens"); tb && tb->type == JVal::Num) {
            think_budget = tb->as_int(think_budget);
            if (think_budget <= 0) req_disable_think_limit = true;
        } else if (const auto* tb2 = jreq.get("thinking_budget_tokens"); tb2 && tb2->type == JVal::Num) {
            think_budget = tb2->as_int(think_budget);
            if (think_budget <= 0) req_disable_think_limit = true;
        }
        const bool disable_think_limit = req_disable_think_limit;
        if (disable_think_limit || think_budget < 0) think_budget = 0;
        const auto* revisit_stages = disable_think_limit ? nullptr : &scfg.think_revisit_stages;
        const auto* revisit_phrases = scfg.think_revisit_phrases.empty() ? nullptr : &scfg.think_revisit_phrases;
        job->think_limit = NcThinkLimit(think_budget, scfg.think_nudge, &tok,
                                        &scfg.think_nudge_ids, &scfg.think_end_ids,
                                        revisit_stages, scfg.think_revisit_count, revisit_phrases);

        if (const auto* js = jreq.get("stop")) {
            if (js->type == JVal::Str && !js->s.empty()) job->stop_seqs.push_back(js->s);
            else if (js->type == JVal::Arr) {
                for (const auto& it : js->arr) {
                    if (it.type == JVal::Str && !it.s.empty()) job->stop_seqs.push_back(it.s);
                }
            }
        }
        jreq = JVal{};  // release parsed JSON tree immediately before image prep and seat wait

        // F1: decode base64, SHA-256 hash, and header-probe token counts before placement
        // (no GPU vision encode yet; data URLs are freed immediately).
        std::vector<NcImageMeta> image_metas;
        if (!image_urls.empty()) {
            int img_status = 200;
            std::string img_err;
            if (!prepare_request_images(eng, image_urls, cli, image_metas, img_status, img_err, &sched.stop)) {
                if (img_status == 400) {
                    send_json_response(cli, 400, "Bad Request",
                        "{\"error\":{\"message\":\"" + json_escape(img_err) + "\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
                } else if (img_status == 503) {
                    send_json_response(cli, 503, "Service Unavailable",
                        "{\"error\":{\"message\":\"" + json_escape(img_err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                } else if (img_status == 500) {
                    send_json_response(cli, 500, "Internal Server Error",
                        "{\"error\":{\"message\":\"" + json_escape(img_err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                }
                return;
            }
        }

        std::vector<int> raw_prompt_ids = tok.encode_chat_v15_messages(msgs, reasoning_effort, tools_json);
        msgs.clear();
        msgs.shrink_to_fit();
        std::string().swap(tools_json);
        if (!image_metas.empty()) {
            std::string exp_err;
            if (!nc_expand_image_placeholders(raw_prompt_ids, TekkenTokenizer::ID_IMG, TekkenTokenizer::ID_IMG_END,
                                              image_metas, job->prompt_ids, job->image_spans, exp_err)) {
                send_json_response(cli, 500, "Internal Server Error",
                    "{\"error\":{\"message\":\"" + json_escape(exp_err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                return;
            }
            image_metas.clear();
            image_metas.shrink_to_fit();
        } else {
            job->prompt_ids = std::move(raw_prompt_ids);
        }
        if ((int)job->prompt_ids.size() >= opts.max_ctx) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Prompt exceeds configured max_ctx\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            return;
        }
        const int room = opts.max_ctx - (int)job->prompt_ids.size();
        if (job->max_tokens > room) job->max_tokens = room;

        job->req_id = sched.req_counter.fetch_add(1, std::memory_order_acq_rel) + 1;
        job->created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        job->arrived_ms = now_ms();
        job->comp_id = "chatcmpl-nc-" + std::to_string(job->created_ts) + "-" + std::to_string(job->req_id);
        job->cors_hdrs = cors_hdrs;

        // B1: check sched.stop under sched.mu so a client thread never enqueues onto an exited scheduler.
        bool stopped_before_enqueue = false;
        {
            std::lock_guard<std::mutex> lk(sched.mu);
            if (sched.stop.load(std::memory_order_acquire)) {
                stopped_before_enqueue = true;
            } else {
                sched.pending.push_back(job);
            }
        }
        if (stopped_before_enqueue) {
            send_json_response(cli, 503, "Service Unavailable",
                "{\"error\":{\"message\":\"server shutting down\",\"type\":\"server_error\"}}", cors_hdrs);
            return;
        }
        sched.cv.notify_one();

        bool client_alive = true;
        bool sse_hdr_sent = false;
        bool sse_started = false;
        auto t_last_sse = std::chrono::steady_clock::now();
        bool in_think = false;
        bool in_tool_call = false;
        bool in_tool_args = false;
        std::string cur_call_name, cur_call_args;
        struct OutToolCall { std::string id, name, arguments; };
        std::vector<OutToolCall> tool_calls_acc;
        std::string utf8_pending, stop_pending, reasoning_acc, content_acc;
        int gen_cnt = 0;
        const char* finish_reason = "length";
        bool hit_stop_seq = false;

        auto ensure_sse_headers = [&]() -> bool {
            if (!job->stream || sse_hdr_sent) return client_alive;
            sse_hdr_sent = true;
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n" +
                cors_hdrs +
                "Connection: close\r\n\r\n";
            client_alive = send_str(cli, sse_hdr);
            if (client_alive) t_last_sse = std::chrono::steady_clock::now();
            return client_alive;
        };

        auto ensure_sse_started = [&]() -> bool {
            if (!job->stream || sse_started) return client_alive;
            if (!ensure_sse_headers()) return false;
            sse_started = true;
            std::ostringstream c0;
            c0 << "data: {\"id\":\"" << job->comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << job->created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            client_alive = send_str(cli, c0.str());
            if (client_alive) t_last_sse = std::chrono::steady_clock::now();
            return client_alive;
        };

        auto wake_scheduler = [&]() {
            {
                std::lock_guard<std::mutex> lk(sched.mu);
                sched.cancel_seq.fetch_add(1, std::memory_order_acq_rel);
            }
            sched.cv.notify_one();
        };

        auto cancel_job = [&]() {
            bool already_done = false;
            {
                std::lock_guard<std::mutex> jlk(job->mu);
                job->cancelled.store(true, std::memory_order_release);
                already_done = job->done;
                if (!job->encode_requested && job->slot < 0) {
                    job->image_spans.clear();
                    job->image_spans.shrink_to_fit();
                } else if (job->encode_requested && !job->encode_done) {
                    // B2: single transition out of EncodingImages when cancelled before encode runs.
                    job->encode_done = true;
                    job->encode_ok = false;
                    if (!already_done) {
                        job->phase.store(HttpBatchJob::Phase::Prefill, std::memory_order_release);
                    }
                }
            }
            if (!already_done) wake_scheduler();
        };

        auto flush_current_tool_call = [&]() -> bool {
            if (!in_tool_call) return true;
            in_tool_call = false;
            in_tool_args = false;
            if (cur_call_name.empty()) { cur_call_args.clear(); return true; }
            OutToolCall tc;
            const size_t idx = tool_calls_acc.size();
            tc.id = "call_nc_" + std::to_string(job->req_id) + "_" + std::to_string(idx);
            tc.name = std::move(cur_call_name);
            tc.arguments = cur_call_args.empty() ? "{}" : std::move(cur_call_args);
            cur_call_name.clear();
            cur_call_args.clear();
            tool_calls_acc.push_back(tc);
            if (!job->stream) return true;
            if (!ensure_sse_started()) return false;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << job->comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << job->created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
               << ",\"id\":\"" << tc.id << "\",\"type\":\"function\",\"function\":{\"name\":\""
               << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments)
               << "\"}}]},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        auto emit_piece = [&](const std::string& piece, bool is_reasoning) -> bool {
            if (piece.empty()) return true;
            if (is_reasoning) reasoning_acc += piece;
            else content_acc += piece;
            if (!job->stream) return true;
            if (!ensure_sse_started()) return false;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << job->comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << job->created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\""
               << (is_reasoning ? "reasoning_content" : "content") << "\":\""
               << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        auto feed_visible_piece = [&](const std::string& piece) -> bool {
            if (piece.empty()) return true;
            if (job->stop_seqs.empty()) {
                if (!emit_piece(piece, false)) { client_alive = false; return false; }
                return true;
            }
            stop_pending += piece;
            size_t earliest = std::string::npos;
            for (const auto& s : job->stop_seqs) {
                if (s.empty()) continue;
                size_t p = stop_pending.find(s);
                if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) earliest = p;
            }
            if (earliest != std::string::npos) {
                if (earliest > 0 && !emit_piece(stop_pending.substr(0, earliest), false)) client_alive = false;
                stop_pending.clear();
                finish_reason = "stop";
                hit_stop_seq = true;
                return false;
            }
            size_t hold = 0;
            for (const auto& s : job->stop_seqs) {
                if (s.size() <= 1) continue;
                const size_t max_k = std::min(stop_pending.size(), s.size() - 1);
                for (size_t k = max_k; k > hold; --k) {
                    if (stop_pending.compare(stop_pending.size() - k, k, s, 0, k) == 0) { hold = k; break; }
                }
            }
            size_t emit_len = stop_pending.size() - hold;
            while (emit_len > 0 && (((unsigned char)stop_pending[emit_len] & 0xC0u) == 0x80u)) --emit_len;
            if (emit_len > 0) {
                std::string safe_out = stop_pending.substr(0, emit_len);
                stop_pending.erase(0, emit_len);
                if (!emit_piece(safe_out, false)) { client_alive = false; return false; }
            }
            return true;
        };

        auto flush_stop_pending = [&]() -> bool {
            if (stop_pending.empty()) return true;
            std::string rem = std::move(stop_pending);
            stop_pending.clear();
            if (!emit_piece(rem, false)) { client_alive = false; return false; }
            return true;
        };

        auto consume_token = [&](int tid) -> bool {
            if (tid == TekkenTokenizer::ID_EOS) { finish_reason = "stop"; return false; }
            ++gen_cnt;
            if (tid == TekkenTokenizer::ID_THINK) {
                if (!utf8_pending.empty()) {
                    bool ok_p = in_think ? emit_piece(utf8_pending, true) : feed_visible_piece(utf8_pending);
                    utf8_pending.clear();
                    if (!ok_p) { if (!hit_stop_seq) client_alive = false; return false; }
                }
                if (!in_think && !flush_stop_pending()) return false;
                in_think = true;
                return gen_cnt < job->max_tokens;
            }
            if (tid == TekkenTokenizer::ID_THINK_END) {
                if (!utf8_pending.empty()) {
                    if (!emit_piece(utf8_pending, in_think)) { client_alive = false; return false; }
                    utf8_pending.clear();
                }
                in_think = false;
                return gen_cnt < job->max_tokens;
            }
            if (!in_think && tid == TekkenTokenizer::ID_TOOL_CALLS) {
                if (!utf8_pending.empty()) {
                    if (in_tool_call) (in_tool_args ? cur_call_args : cur_call_name) += utf8_pending;
                    else if (!feed_visible_piece(utf8_pending)) return false;
                    utf8_pending.clear();
                }
                if (!in_tool_call && !flush_stop_pending()) return false;
                if (!flush_current_tool_call()) { client_alive = false; return false; }
                in_tool_call = true;
                in_tool_args = false;
                return gen_cnt < job->max_tokens;
            }
            if (!in_think && in_tool_call && tid == TekkenTokenizer::ID_ARGS) {
                if (!utf8_pending.empty()) { cur_call_name += utf8_pending; utf8_pending.clear(); }
                in_tool_args = true;
                return gen_cnt < job->max_tokens;
            }
            utf8_pending += tok.decode_token(tid, false);
            std::string ready = flush_complete_utf8(utf8_pending);
            if (!ready.empty()) {
                if (in_think) {
                    if (!emit_piece(ready, true)) { client_alive = false; return false; }
                } else if (in_tool_call) {
                    (in_tool_args ? cur_call_args : cur_call_name) += ready;
                } else {
                    if (!feed_visible_piece(ready)) return false;
                }
            }
            return gen_cnt < job->max_tokens;
        };

        bool failed = false;
        int fail_http_status = 500;
        std::string err_msg;
        bool stop_consuming = false;
        while (!stop_consuming) {
            std::vector<int> batch_toks;
            bool is_done = false;
            bool need_encode = false;
            int enc_from = 0;
            {
                std::unique_lock<std::mutex> lk(job->mu);
                job->cv.wait_for(lk, std::chrono::milliseconds(200), [&]() {
                    return !job->out_tokens.empty() || job->done ||
                           (job->encode_requested && !job->encode_done) ||
                           sched.stop.load(std::memory_order_acquire);
                });
                while (!job->out_tokens.empty()) {
                    batch_toks.push_back(job->out_tokens.front());
                    job->out_tokens.pop_front();
                }
                is_done = job->done;
                failed = job->failed;
                if (failed) {
                    fail_http_status = job->fail_http_status;
                    err_msg = job->err_msg;
                }
                if (!is_done && job->encode_requested && !job->encode_done) {
                    need_encode = true;
                    enc_from = job->encode_from_pos;
                }
            }
            if (need_encode) {
                std::string enc_err;
                bool enc_cancelled = false;
                bool enc_stopped = false;
                bool enc_bad_input = false;
                const bool enc_ok = nc_encode_needed_image_spans(
                    job->image_spans,
                    enc_from,
                    img_cache,
                    [&](const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& bf16,
                        int& ntok, std::string& eerr, bool& bad_in) -> bool {
                        return eng.encode_image_bytes(raw, raw_len, bf16, ntok, eerr, &bad_in);
                    },
                    [&]() -> bool {
                        if (sched.stop.load(std::memory_order_acquire)) { enc_stopped = true; return true; }
                        if (nc_sock_peer_closed(cli)) return true;
                        if (job->stream) {
                            const auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t_last_sse).count();
                            const int64_t ka_ms = sse_hdr_sent ? 10000LL : 5000LL;
                            if (idle_ms >= ka_ms) {
                                if (!ensure_sse_headers() || !send_str(cli, ": keep-alive\n\n")) {
                                    client_alive = false;
                                    return true;
                                }
                                t_last_sse = std::chrono::steady_clock::now();
                            }
                        }
                        return false;
                    },
                    enc_err,
                    enc_cancelled,
                    enc_bad_input);

                // B2: perform the single EncodingImages -> Prefill handoff under `job->mu`,
                // and only if the scheduler has not already reclaimed the job on shutdown (`!already_done`).
                bool already_done = false;
                bool did_handoff = false;
                {
                    std::lock_guard<std::mutex> jlk(job->mu);
                    already_done = job->done;
                    if (!job->encode_done) {
                        job->encode_ok = enc_ok;
                        job->encode_done = true;
                        job->encode_http_status = enc_bad_input ? 400 : 500;
                        if (!enc_ok) job->encode_err = enc_stopped ? "server shutting down" : enc_err;
                        if (enc_cancelled && !enc_stopped) {
                            job->cancelled.store(true, std::memory_order_release);
                        }
                        if (!already_done) {
                            job->phase.store(HttpBatchJob::Phase::Prefill, std::memory_order_release);
                            did_handoff = true;
                        }
                    }
                    if (already_done && job->failed) {
                        failed = true;
                        fail_http_status = job->fail_http_status;
                        err_msg = job->err_msg;
                    }
                }
                if (did_handoff) wake_scheduler();
                if (enc_cancelled && !enc_stopped) {
                    client_alive = false;
                }
                if (already_done) break;
                if (enc_stopped) {
                    failed = true;
                    fail_http_status = 500;
                    err_msg = "server shutting down";
                    break;
                }
                if (enc_cancelled) break;
                if (!enc_ok) {
                    failed = true;
                    fail_http_status = enc_bad_input ? 400 : 500;
                    err_msg = enc_err;
                    break;
                }
                continue;
            }
            if (batch_toks.empty() && !is_done) {
                if (sched.stop.load(std::memory_order_acquire)) {
                    failed = true;
                    fail_http_status = 500;
                    err_msg = "server shutting down";
                    break;
                }
                if (nc_sock_peer_closed(cli)) {
                    client_alive = false;
                    cancel_job();
                    break;
                }
                if (job->stream) {
                    const auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t_last_sse).count();
                    const int64_t ka_ms = sse_hdr_sent ? 10000LL : 5000LL;
                    if (idle_ms >= ka_ms) {
                        if (!ensure_sse_headers() || !send_str(cli, ": keep-alive\n\n")) {
                            client_alive = false;
                            cancel_job();
                            break;
                        }
                        t_last_sse = std::chrono::steady_clock::now();
                    }
                }
                continue;
            }
            if (!batch_toks.empty() && job->stream && !sse_started) {
                if (!ensure_sse_started()) {
                    cancel_job();
                    break;
                }
            }
            for (int tid : batch_toks) {
                if (!consume_token(tid)) {
                    stop_consuming = true;
                    cancel_job();
                    break;
                }
            }
            if (!batch_toks.empty() && job->stream && client_alive) {
                t_last_sse = std::chrono::steady_clock::now();
            }
            if (is_done || !client_alive) break;
        }

        if (failed) {
            if (client_alive) {
                if (!sse_hdr_sent) {
                    if (fail_http_status == 400) {
                        send_json_response(cli, 400, "Bad Request",
                            "{\"error\":{\"message\":\"" + json_escape(err_msg) + "\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
                    } else {
                        send_json_response(cli, 500, "Internal Server Error",
                            "{\"error\":{\"message\":\"" + json_escape(err_msg) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                    }
                } else {
                    std::string ev = "data: {\"error\":{\"message\":\"" + json_escape(err_msg) +
                                     "\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n";
                    send_str(cli, ev);
                }
            }
            return;
        }

        if (client_alive && !hit_stop_seq) {
            if (!utf8_pending.empty()) {
                const std::string rep = "\xEF\xBF\xBD";
                if (in_think) emit_piece(rep, true);
                else if (in_tool_call) (in_tool_args ? cur_call_args : cur_call_name) += rep;
                else feed_visible_piece(rep);
                utf8_pending.clear();
            }
            if (in_tool_call && !flush_current_tool_call()) client_alive = false;
            if (client_alive && !hit_stop_seq) flush_stop_pending();
        }
        if (!tool_calls_acc.empty() && std::string(finish_reason) == "stop") {
            finish_reason = "tool_calls";
        }

        // B5: take a single locked snapshot of scheduler-written stats to avoid data races on cancel/stop-seq.
        int snap_slot = -1;
        int cache_n = 0;
        int pp_n = 0;
        double pp_ms = 0.0;
        double tg_ms = 0.0;
        double hit_pct = 0.0;
        double mtp_pct = 0.0;
        NcKvResidentStats kv_res_snap;
        {
            std::lock_guard<std::mutex> jlk(job->mu);
            snap_slot = job->slot;
            cache_n = job->cache_n;
            pp_n = job->delta_n;
            pp_ms = job->pp_ms;
            tg_ms = job->tg_ms;
            hit_pct = job->hit_pct;
            mtp_pct = job->mtp_pct;
            kv_res_snap = job->kv_res_stats;
        }
        const int pp_total_n = (int)job->prompt_ids.size();
        const int pred_n = std::max(0, gen_cnt - 1);
        const double pp_tps = (double)pp_n / std::max(pp_ms / 1000.0, 1e-9);
        const double tg_tps = (double)pred_n / std::max(tg_ms / 1000.0, 1e-9);

        std::ostringstream tail;
        tail << "\"usage\":{\"prompt_tokens\":" << pp_total_n
             << ",\"completion_tokens\":" << gen_cnt
             << ",\"total_tokens\":" << (pp_total_n + gen_cnt)
             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}}"
             << ",\"timings\":{\"cache_n\":" << cache_n << ",\"prompt_n\":" << pp_n
             << ",\"prompt_ms\":" << pp_ms
             << ",\"prompt_per_second\":" << pp_tps
             << ",\"predicted_n\":" << pred_n
             << ",\"predicted_ms\":" << tg_ms
             << ",\"predicted_per_second\":" << tg_tps
             << ",\"vram_hit_pct\":" << hit_pct
             << ",\"mtp_accept_pct\":" << mtp_pct;
        if (kv_res_snap.active) {
            tail << ",\"kv_resident_selected\":" << kv_res_snap.rows_selected
                 << ",\"kv_resident_hits\":" << kv_res_snap.hits
                 << ",\"kv_resident_misses\":" << kv_res_snap.misses
                 << ",\"kv_resident_bytes_copied\":" << kv_res_snap.bytes_copied
                 << ",\"kv_resident_pinned_bytes\":" << kv_res_snap.pinned_bytes
                 << ",\"kv_resident_total_pinned_bytes\":" << kv_res_snap.total_pinned_bytes
                 << ",\"kv_resident_total_reserved_bytes\":" << kv_res_snap.total_reserved_bytes;
        }
        tail << "}";

        if (job->stream) {
            if (client_alive && ensure_sse_started()) {
                std::ostringstream fin;
                fin << "data: {\"id\":\"" << job->comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    << job->created_ts << ",\"model\":\"" << json_escape(model_id)
                    << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}],"
                    << tail.str() << "}\n\ndata: [DONE]\n\n";
                send_str(cli, fin.str());
            }
        } else if (client_alive) {
            std::ostringstream body;
            body << "{\"id\":\"" << job->comp_id << "\",\"object\":\"chat.completion\",\"created\":"
                 << job->created_ts << ",\"model\":\"" << json_escape(model_id)
                 << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
            if (content_acc.empty() && !tool_calls_acc.empty()) body << "null";
            else body << "\"" << json_escape(content_acc) << "\"";
            if (!reasoning_acc.empty()) body << ",\"reasoning_content\":\"" << json_escape(reasoning_acc) << "\"";
            if (!tool_calls_acc.empty()) {
                body << ",\"tool_calls\":[";
                for (size_t i = 0; i < tool_calls_acc.size(); ++i) {
                    if (i > 0) body << ',';
                    body << "{\"id\":\"" << json_escape(tool_calls_acc[i].id)
                         << "\",\"type\":\"function\",\"function\":{\"name\":\""
                         << json_escape(tool_calls_acc[i].name) << "\",\"arguments\":\""
                         << json_escape(tool_calls_acc[i].arguments) << "\"}}";
                }
                body << "]";
            }
            body << "},\"finish_reason\":\"" << finish_reason << "\"}]," << tail.str() << "}";
            send_json_response(cli, 200, "OK", body.str(), cors_hdrs);
        }

        if (kv_res_snap.active) {
            const double kv_hp = kv_res_snap.rows_selected > 0
                ? (100.0 * (double)kv_res_snap.hits / (double)kv_res_snap.rows_selected) : 0.0;
            std::fprintf(stderr,
                "[nc-http] #%llu slot=%d %s pp=%d (%.1f tok/s) tg=%d (%.2f tok/s) kv_res=%llu/%llu (%.1f%%, %.2f MiB) finish=%s\n",
                (unsigned long long)job->req_id, snap_slot, job->stream ? "SSE" : "JSON",
                pp_n, pp_tps, gen_cnt, tg_tps,
                (unsigned long long)kv_res_snap.hits, (unsigned long long)kv_res_snap.rows_selected,
                kv_hp, (double)kv_res_snap.bytes_copied / (1024.0 * 1024.0), finish_reason);
        } else {
            std::fprintf(stderr,
                "[nc-http] #%llu slot=%d %s pp=%d (%.1f tok/s) tg=%d (%.2f tok/s) finish=%s\n",
                (unsigned long long)job->req_id, snap_slot, job->stream ? "SSE" : "JSON",
                pp_n, pp_tps, gen_cnt, tg_tps, finish_reason);
        }
        std::fflush(stderr);
    };

    for (;;) {
        sockaddr_in cli_addr{};
#ifdef _WIN32
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        nc_sock_t cli = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli == NC_INVALID_SOCK) continue;
        {
            std::lock_guard<std::mutex> lk(sched.active_threads_mu);
            ++sched.active_client_threads;
            sched.active_client_socks.insert(cli);
        }
        std::thread(handle_client, cli).detach();
    }

    {
        std::lock_guard<std::mutex> lk(sched.mu);
        sched.stop.store(true, std::memory_order_release);
    }
    sched.cv.notify_all();
    // B1: shut down all still-registered client sockets under active_threads_mu so blocked recv/send_all
    // unblocks immediately without ever touching a socket number that was already closed and reused.
    {
        std::lock_guard<std::mutex> lk(sched.active_threads_mu);
        for (nc_sock_t cfd : sched.active_client_socks) {
            nc_shutdown_sock(cfd);
        }
    }
    if (gpu_thread.joinable()) gpu_thread.join();
    {
        std::unique_lock<std::mutex> lk(sched.active_threads_mu);
        sched.active_threads_cv.wait(lk, [&]() { return sched.active_client_threads == 0; });
    }
    nc_close_sock(srv);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

inline int run_openai_http_server(NcEngine& eng,
                                  const TekkenTokenizer& tok,
                                  const NcEngineOpts& opts,
                                  const NcHttpServerConfig& scfg,
                                  const NcSampleFn& sample_fn) {
    using namespace http_detail;
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "ERROR: WSAStartup failed\n");
        return 1;
    }
#else
    ::signal(SIGPIPE, SIG_IGN);
#endif

    nc_sock_t srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == NC_INVALID_SOCK) {
        std::fprintf(stderr, "ERROR: failed to create TCP socket\n");
        return 1;
    }
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)scfg.port);
    if (scfg.host == "0.0.0.0" || scfg.host.empty()) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, scfg.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "ERROR: invalid --host IPv4 address: %s\n", scfg.host.c_str());
        nc_close_sock(srv);
        return 1;
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "ERROR: bind(%s:%d) failed\n", scfg.host.c_str(), scfg.port);
        nc_close_sock(srv);
        return 1;
    }
    if (::listen(srv, 16) != 0) {
        std::fprintf(stderr, "ERROR: listen(%s:%d) failed\n", scfg.host.c_str(), scfg.port);
        nc_close_sock(srv);
        return 1;
    }

    const auto& pl = eng.placement();
    std::string model_id = scfg.served_model_name;
    if (model_id.empty()) {
        std::string p = opts.model_dir;
        while (!p.empty() && (p.back() == '/' || p.back() == '\\')) p.pop_back();
        size_t sl = p.find_last_of("/\\");
        model_id = (sl == std::string::npos) ? p : p.substr(sl + 1);
        if (model_id.empty()) model_id = "nemochonk-nano-95b";
    }

    const bool bind_loopback = is_loopback_host(scfg.host);
    std::fprintf(stderr,
        "[nc-http] OpenAI-compatible HTTP+SSE server listening on http://%s:%d/v1\n"
        "[nc-http] model=%s gpus=%d peer=%d mtp=%d (depth=%d) max_ctx=%d slots=%d vram_experts=%d/%d\n"
        "[nc-http] Strata Web UI: add OpenAI-compatible connection with base URL http://%s:%d/v1\n",
        scfg.host.c_str(), scfg.port, model_id.c_str(), pl.num_gpus, opts.peer_device,
        (int)pl.mtp_loaded, opts.mtp_depth, opts.max_ctx, eng.num_slots(), pl.total_vram_experts, pl.total_moe_experts,
        scfg.host.c_str(), scfg.port);
    if (!bind_loopback) {
        std::fprintf(stderr,
            "[nc-http] WARNING: binding to non-loopback host '%s' without authentication! "
            "Wildcard CORS disabled (loopback Origin only); protect this port with a firewall or reverse proxy.\n",
            scfg.host.c_str());
    }
    std::fflush(stderr);

    if (eng.num_slots() > 1) {
        return run_openai_http_server_batched(eng, tok, opts, scfg, std::move(sample_fn), srv, model_id, bind_loopback);
    }

    uint64_t req_counter = 0;
    NcImageCache img_cache;

    for (;;) {
        sockaddr_in cli_addr{};
#ifdef _WIN32
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        nc_sock_t cli = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli == NC_INVALID_SOCK) continue;
        int nodelay = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
        nc_enable_tcp_keepalive(cli);
#ifdef _WIN32
        DWORD rcv_to = 30000;
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
#else
        timeval rcv_to{30, 0};
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &rcv_to, sizeof(rcv_to));
#endif

        HttpRequest req;
        const HttpReadStatus rd_st = read_http_request(cli, req);
        if (rd_st != HttpReadStatus::Ok) {
            std::string req_origin;
            if (auto oit = req.headers.find("origin"); oit != req.headers.end()) req_origin = oit->second;
            const std::string err_cors = build_cors_headers(bind_loopback, req_origin);
            if (rd_st == HttpReadStatus::PayloadTooLarge) {
                send_json_response(cli, 413, "Payload Too Large",
                    "{\"error\":{\"message\":\"Request body exceeds 512 MiB limit\",\"type\":\"invalid_request_error\"}}", err_cors);
            } else if (rd_st == HttpReadStatus::BadRequest) {
                send_json_response(cli, 400, "Bad Request",
                    "{\"error\":{\"message\":\"Malformed HTTP request\",\"type\":\"invalid_request_error\"}}", err_cors);
            }
            nc_close_sock(cli);
            continue;
        }

        std::string req_origin;
        if (auto oit = req.headers.find("origin"); oit != req.headers.end()) req_origin = oit->second;
        const std::string cors_hdrs = build_cors_headers(bind_loopback, req_origin);

        if (req.method == "OPTIONS") {
            std::string resp =
                "HTTP/1.1 204 No Content\r\n" +
                cors_hdrs +
                "Content-Length: 0\r\nConnection: close\r\n\r\n";
            send_str(cli, resp);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"arch\":\"nemochonk\",\"model\":\"" << json_escape(model_id)
                << "\",\"gpus\":" << pl.num_gpus
                << ",\"peer_device\":" << opts.peer_device
                << ",\"peer_direct\":" << opts.peer_direct_signal
                << ",\"mtp\":" << (pl.mtp_loaded ? "true" : "false")
                << ",\"mtp_depth\":" << opts.mtp_depth
                << ",\"max_ctx\":" << opts.max_ctx
                << ",\"vram_experts\":" << pl.total_vram_experts
                << ",\"total_experts\":" << pl.total_moe_experts
                << ",\"requests_served\":" << req_counter << "}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && req.path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << opts.max_ctx
                << "},\"total_slots\":1,\"arch\":\"nemochonk\",\"model_path\":\""
                << json_escape(model_id) << "\"}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(model_id)
                << "\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"strata-nemochonk\"}]}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method != "POST" || (req.path != "/v1/chat/completions" && req.path != "/chat/completions")) {
            send_json_response(cli, 404, "Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"not_found\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        JVal jreq;
        {
            JParser parser{req.body, 0};
            const bool parsed = parser.parse_value(jreq) && jreq.type == JVal::Obj;
            std::string().swap(req.body);
            if (!parsed) {
                send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
                nc_close_sock(cli);
                continue;
            }
        }

        JVal* jmsgs = jreq.get_mut("messages");
        if (!jmsgs || jmsgs->type != JVal::Arr || jmsgs->arr.empty()) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        if (const JVal* jrf = jreq.get("response_format"); jrf && jrf->type != JVal::Null) {
            const bool is_text = (jrf->type == JVal::Obj && jrf->get("type") && jrf->get("type")->as_str() == "text");
            if (!is_text) {
                send_json_response(cli, 400, "Bad Request",
                    "{\"error\":{\"message\":\"response_format is not supported by standalone --port; use serve.server for structured outputs\",\"type\":\"invalid_request_error\"}}",
                    cors_hdrs);
                nc_close_sock(cli);
                continue;
            }
        }

        std::vector<TekkenTokenizer::ChatMessage> msgs;
        std::vector<std::string> image_urls;
        parse_openai_chat_messages(*jmsgs, msgs, image_urls);

        std::string tools_json;
        const JVal* jtc_choice = jreq.get("tool_choice");
        const bool tools_disabled = (jtc_choice && jtc_choice->type == JVal::Str && jtc_choice->s == "none");
        if (!tools_disabled) {
            if (const auto* jtools = jreq.get("tools"); jtools && jtools->type == JVal::Arr && !jtools->arr.empty()) {
                tools_json = jtools->dump();
            }
        }

        bool stream = jreq.get("stream") ? jreq.get("stream")->as_bool(false) : false;
        int max_tokens = scfg.default_max_tokens;
        if (const auto* mt = jreq.get("max_completion_tokens")) max_tokens = mt->as_int(max_tokens);
        else if (const auto* mt2 = jreq.get("max_tokens")) max_tokens = mt2->as_int(max_tokens);
        if (max_tokens < 1) max_tokens = 1;

        float temp = jreq.get("temperature") ? (float)jreq.get("temperature")->as_num(scfg.default_temp) : scfg.default_temp;
        float top_p = jreq.get("top_p") ? (float)jreq.get("top_p")->as_num(scfg.default_top_p) : scfg.default_top_p;
        float min_p = jreq.get("min_p") ? (float)jreq.get("min_p")->as_num(scfg.default_min_p) : scfg.default_min_p;
        int top_k = jreq.get("top_k") ? jreq.get("top_k")->as_int(scfg.default_top_k) : scfg.default_top_k;
        uint64_t seed = jreq.get("seed") ? (uint64_t)std::llround(jreq.get("seed")->as_num((double)scfg.default_seed)) : scfg.default_seed;

        std::string reasoning_effort = scfg.default_reasoning_effort;
        if (const auto* re = jreq.get("reasoning_effort")) reasoning_effort = re->as_str(reasoning_effort);
        if (const auto* ctk = jreq.get("chat_template_kwargs")) {
            if (const auto* et = ctk->get("enable_thinking")) {
                if (et->type == JVal::Bool && !et->b) reasoning_effort = "none";
            }
            if (const auto* re2 = ctk->get("reasoning_effort")) reasoning_effort = re2->as_str(reasoning_effort);
        }

        int think_budget = scfg.think_budget;
        bool req_disable_think_limit = false;
        if (const auto* tb = jreq.get("reasoning_budget_tokens"); tb && tb->type == JVal::Num) {
            think_budget = tb->as_int(think_budget);
            if (think_budget <= 0) req_disable_think_limit = true;
        } else if (const auto* tb2 = jreq.get("thinking_budget_tokens"); tb2 && tb2->type == JVal::Num) {
            think_budget = tb2->as_int(think_budget);
            if (think_budget <= 0) req_disable_think_limit = true;
        }
        if (think_budget < 0) think_budget = 0;

        std::vector<std::string> stop_seqs;
        if (const auto* js = jreq.get("stop")) {
            if (js->type == JVal::Str && !js->s.empty()) stop_seqs.push_back(js->s);
            else if (js->type == JVal::Arr) {
                for (const auto& it : js->arr) {
                    if (it.type == JVal::Str && !it.s.empty()) stop_seqs.push_back(it.s);
                }
            }
        }
        jreq = JVal{};

        std::vector<NcImageMeta> image_metas;
        if (!image_urls.empty()) {
            int img_status = 200;
            std::string img_err;
            if (!prepare_request_images(eng, image_urls, cli, image_metas, img_status, img_err)) {
                if (img_status == 400) {
                    send_json_response(cli, 400, "Bad Request",
                        "{\"error\":{\"message\":\"" + json_escape(img_err) + "\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
                } else if (img_status == 500) {
                    send_json_response(cli, 500, "Internal Server Error",
                        "{\"error\":{\"message\":\"" + json_escape(img_err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                }
                nc_close_sock(cli);
                continue;
            }
        }

        std::vector<int> raw_prompt_ids = tok.encode_chat_v15_messages(msgs, reasoning_effort, tools_json);
        msgs.clear();
        msgs.shrink_to_fit();
        std::string().swap(tools_json);
        std::vector<int> prompt_ids;
        std::vector<NcImageSpan> image_spans;
        if (!image_metas.empty()) {
            std::string exp_err;
            if (!nc_expand_image_placeholders(raw_prompt_ids, TekkenTokenizer::ID_IMG, TekkenTokenizer::ID_IMG_END,
                                              image_metas, prompt_ids, image_spans, exp_err)) {
                send_json_response(cli, 500, "Internal Server Error",
                    "{\"error\":{\"message\":\"" + json_escape(exp_err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                nc_close_sock(cli);
                continue;
            }
            image_metas.clear();
            image_metas.shrink_to_fit();
        } else {
            prompt_ids = std::move(raw_prompt_ids);
        }
        if ((int)prompt_ids.size() >= opts.max_ctx) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Prompt exceeds configured max_ctx\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        int room = opts.max_ctx - (int)prompt_ids.size();
        if (max_tokens > room) max_tokens = room;

        ++req_counter;
        const int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string comp_id = "chatcmpl-nc-" + std::to_string(created_ts) + "-" + std::to_string(req_counter);

        std::string err;
        const int cache_n = eng.reuse_prefix(prompt_ids.data(), (int)prompt_ids.size(), err);
        if (cache_n < 0) {
            send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        if (nc_has_unencoded_image_spans(image_spans, cache_n)) {
            std::string enc_err;
            bool enc_cancelled = false;
            bool enc_bad_input = false;
            const bool enc_ok = nc_encode_needed_image_spans(
                image_spans,
                cache_n,
                img_cache,
                [&](const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& bf16,
                    int& ntok, std::string& eerr, bool& bad_in) -> bool {
                    return eng.encode_image_bytes(raw, raw_len, bf16, ntok, eerr, &bad_in);
                },
                [&]() -> bool { return nc_sock_peer_closed(cli); },
                enc_err,
                enc_cancelled,
                enc_bad_input);
            if (!enc_ok) {
                if (!enc_cancelled) {
                    if (enc_bad_input) {
                        send_json_response(cli, 400, "Bad Request",
                            "{\"error\":{\"message\":\"" + json_escape(enc_err) + "\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
                    } else {
                        send_json_response(cli, 500, "Internal Server Error",
                            "{\"error\":{\"message\":\"" + json_escape(enc_err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                    }
                }
                nc_close_sock(cli);
                continue;
            }
        } else {
            nc_release_span_raw_bytes(image_spans);
        }
        const int delta_n = (int)prompt_ids.size() - cache_n;
        eng.reset_stats();
        eng.reset_kv_resident_stats(0);
        std::mt19937_64 rng(seed);
        std::vector<float> logits;
        int next_id = 0;
        auto t_pp0 = std::chrono::steady_clock::now();

        // Save a prefix checkpoint at the deepest turn boundary ([/INST], [/TOOL_RESULTS], or EOS) before the tail
        // so follow-up turns and branched retries reuse the KV+GDP prefix (including picture chats).
        const int split_pos = nc_prefix_split_pos(
            prompt_ids.data(), (int)prompt_ids.size(), cache_n,
            TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END,
            TekkenTokenizer::ID_TOOL_RESULTS_END);
        const auto slices = nc_build_prefill_slices(
            (int)prompt_ids.size(), image_spans, cache_n, split_pos);
        const int H = eng.config().dim;
        bool pp_ok = true;
        for (size_t si = 0; si < slices.size() && pp_ok; ++si) {
            const auto& slc = slices[si];
            const bool is_final = (si + 1 == slices.size());
            if (slc.is_image) {
                const bool want_logits = is_final && (temp > 0.0f);
                pp_ok = eng.forward_embeddings_bf16(
                    slc.img->emb_bf16.data() + (size_t)slc.img_off * (size_t)H,
                    slc.len, want_logits, want_logits ? &logits : nullptr,
                    is_final ? &next_id : nullptr, err,
                    prompt_ids.data() + slc.start_pos);
                if (pp_ok && want_logits) {
                    next_id = sample_fn(logits, temp, top_p, min_p, top_k, rng);
                }
            } else if (is_final) {
                pp_ok = eng.forward_and_sample(
                    prompt_ids.data() + slc.start_pos, slc.len,
                    temp, top_p, min_p, top_k, rng(), &next_id, err);
            } else {
                pp_ok = eng.forward_tokens(
                    prompt_ids.data() + slc.start_pos, slc.len, false, nullptr, nullptr, err);
            }
            if (pp_ok && slc.checkpoint_after && eng.cur_pos() >= 16) {
                eng.save_prefix_checkpoint();
            }
        }
        if (!pp_ok) {
            send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        auto t_pp1 = std::chrono::steady_clock::now();
        double pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();
        if ((int)prompt_ids.size() >= 16) eng.save_prefix_checkpoint();

        bool client_alive = true;
        if (stream) {
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n" +
                cors_hdrs +
                "Connection: close\r\n\r\n";
            client_alive = send_str(cli, sse_hdr);
            if (client_alive) {
                std::ostringstream c0;
                c0 << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                client_alive = send_str(cli, c0.str());
            }
        }

        eng.reset_stats();
        auto t_tg0 = std::chrono::steady_clock::now();
        bool in_think = false;
        bool in_tool_call = false;
        bool in_tool_args = false;
        std::string cur_call_name;
        std::string cur_call_args;
        struct OutToolCall {
            std::string id;
            std::string name;
            std::string arguments;
        };
        std::vector<OutToolCall> tool_calls_acc;
        std::string utf8_pending;
        std::string stop_pending;
        std::string reasoning_acc, content_acc;
        int gen_cnt = 0;
        const char* finish_reason = "length";
        bool hit_stop_seq = false;

        auto flush_current_tool_call = [&]() -> bool {
            if (!in_tool_call) return true;
            in_tool_call = false;
            in_tool_args = false;
            if (cur_call_name.empty()) {
                cur_call_args.clear();
                return true;
            }
            OutToolCall tc;
            const size_t idx = tool_calls_acc.size();
            tc.id = "call_nc_" + std::to_string(req_counter) + "_" + std::to_string(idx);
            tc.name = std::move(cur_call_name);
            tc.arguments = cur_call_args.empty() ? "{}" : std::move(cur_call_args);
            cur_call_name.clear();
            cur_call_args.clear();
            tool_calls_acc.push_back(tc);
            if (!stream) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
               << ",\"id\":\"" << tc.id << "\",\"type\":\"function\",\"function\":{\"name\":\""
               << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments)
               << "\"}}]},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        auto emit_piece = [&](const std::string& piece, bool is_reasoning) -> bool {
            if (piece.empty()) return true;
            if (is_reasoning) reasoning_acc += piece;
            else content_acc += piece;
            if (!stream) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\""
               << (is_reasoning ? "reasoning_content" : "content") << "\":\""
               << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        // Process visible content through stop_pending holdback so stop sequences NEVER leak to SSE.
        // Returns true if generation should continue, false if a stop sequence matched or socket closed.
        auto feed_visible_piece = [&](const std::string& piece) -> bool {
            if (piece.empty()) return true;
            if (stop_seqs.empty()) {
                if (!emit_piece(piece, false)) { client_alive = false; return false; }
                return true;
            }
            stop_pending += piece;
            size_t earliest = std::string::npos;
            for (const auto& s : stop_seqs) {
                if (s.empty()) continue;
                size_t p = stop_pending.find(s);
                if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                    earliest = p;
                }
            }
            if (earliest != std::string::npos) {
                if (earliest > 0) {
                    if (!emit_piece(stop_pending.substr(0, earliest), false)) client_alive = false;
                }
                stop_pending.clear();
                finish_reason = "stop";
                hit_stop_seq = true;
                return false;
            }
            size_t hold = 0;
            for (const auto& s : stop_seqs) {
                if (s.size() <= 1) continue;
                const size_t max_k = std::min(stop_pending.size(), s.size() - 1);
                for (size_t k = max_k; k > hold; --k) {
                    if (stop_pending.compare(stop_pending.size() - k, k, s, 0, k) == 0) {
                        hold = k;
                        break;
                    }
                }
            }
            size_t emit_len = stop_pending.size() - hold;
            // Never split a multi-byte UTF-8 sequence when holding back a suffix
            while (emit_len > 0 && (((unsigned char)stop_pending[emit_len] & 0xC0u) == 0x80u)) {
                --emit_len;
            }
            if (emit_len > 0) {
                std::string safe_out = stop_pending.substr(0, emit_len);
                stop_pending.erase(0, emit_len);
                if (!emit_piece(safe_out, false)) { client_alive = false; return false; }
            }
            return true;
        };

        auto flush_stop_pending = [&]() -> bool {
            if (stop_pending.empty()) return true;
            std::string rem = std::move(stop_pending);
            stop_pending.clear();
            if (!emit_piece(rem, false)) { client_alive = false; return false; }
            return true;
        };

        auto consume_token = [&](int tid) -> bool {
            if (tid == TekkenTokenizer::ID_EOS) {
                finish_reason = "stop";
                return false;
            }
            ++gen_cnt;
            if (tid == TekkenTokenizer::ID_THINK) {
                if (!utf8_pending.empty()) {
                    bool ok_p = in_think ? emit_piece(utf8_pending, true) : feed_visible_piece(utf8_pending);
                    utf8_pending.clear();
                    if (!ok_p) { if (!hit_stop_seq) client_alive = false; return false; }
                }
                if (!in_think && !flush_stop_pending()) return false;
                in_think = true;
                return gen_cnt < max_tokens;
            }
            if (tid == TekkenTokenizer::ID_THINK_END) {
                if (!utf8_pending.empty()) {
                    if (!emit_piece(utf8_pending, in_think)) { client_alive = false; return false; }
                    utf8_pending.clear();
                }
                in_think = false;
                return gen_cnt < max_tokens;
            }
            if (!in_think && tid == TekkenTokenizer::ID_TOOL_CALLS) {
                if (!utf8_pending.empty()) {
                    if (in_tool_call) {
                        (in_tool_args ? cur_call_args : cur_call_name) += utf8_pending;
                    } else if (!feed_visible_piece(utf8_pending)) {
                        return false;
                    }
                    utf8_pending.clear();
                }
                if (!in_tool_call && !flush_stop_pending()) return false;
                if (!flush_current_tool_call()) { client_alive = false; return false; }
                in_tool_call = true;
                in_tool_args = false;
                return gen_cnt < max_tokens;
            }
            if (!in_think && in_tool_call && tid == TekkenTokenizer::ID_ARGS) {
                if (!utf8_pending.empty()) {
                    cur_call_name += utf8_pending;
                    utf8_pending.clear();
                }
                in_tool_args = true;
                return gen_cnt < max_tokens;
            }
            utf8_pending += tok.decode_token(tid, false);
            std::string ready = flush_complete_utf8(utf8_pending);
            if (!ready.empty()) {
                if (in_think) {
                    if (!emit_piece(ready, true)) { client_alive = false; return false; }
                } else if (in_tool_call) {
                    (in_tool_args ? cur_call_args : cur_call_name) += ready;
                } else {
                    if (!feed_visible_piece(ready)) return false;
                }
            }
            return gen_cnt < max_tokens;
        };

        const bool disable_think_limit = req_disable_think_limit;
        const int eff_think_budget = disable_think_limit ? 0 : think_budget;
        const auto* revisit_stages = disable_think_limit ? nullptr : &scfg.think_revisit_stages;
        const auto* revisit_phrases = scfg.think_revisit_phrases.empty() ? nullptr : &scfg.think_revisit_phrases;
        NcThinkLimit think_limit(eff_think_budget, scfg.think_nudge, &tok,
                                 &scfg.think_nudge_ids, &scfg.think_end_ids,
                                 revisit_stages, scfg.think_revisit_count, revisit_phrases);
        NcEmitFilter emit_filter{[&](int tid) { return think_limit.next(tid); }, TekkenTokenizer::ID_EOS};
        next_id = think_limit.next(next_id);
        while (client_alive && gen_cnt < max_tokens) {
            if (!consume_token(next_id)) break;
            if ((pl.mtp_loaded || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample)) {
                std::vector<int> step_toks;
                emit_filter.left = max_tokens - gen_cnt;
                const bool step_ok = temp <= 0.0f
                    ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err, &emit_filter)
                    : eng.step_mtp_sample(next_id, opts.mtp_depth, NcSamplingParams{temp, top_p, min_p, top_k}, rng,
                                          step_toks, err, &emit_filter);
                if (!step_ok) {
                    std::fprintf(stderr, "[nc-http] MTP step error: %s\n", err.c_str());
                    break;
                }
                bool keep_going = true;
                for (size_t si = 0; si + 1 < step_toks.size() && client_alive; ++si) {
                    if (!consume_token(step_toks[si])) { keep_going = false; break; }
                }
                if (!keep_going || !client_alive || gen_cnt >= max_tokens) break;
                next_id = step_toks.back();
            } else {
                if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                    std::fprintf(stderr, "[nc-http] decode error: %s\n", err.c_str());
                    break;
                }
                next_id = think_limit.next(next_id);
            }
        }
        if (think_limit.triggered()) {
            std::fprintf(stderr, "[nc-http] #%llu think limit: take-back reminder at %s, reminder at %d, closed at %d, thinking %d\n",
                         (unsigned long long)req_counter, think_limit.format_revisit_at().c_str(),
                         think_limit.nudge_at, think_limit.closed_at,
                         think_limit.last_thinking_tokens());
        }
        if (client_alive && !hit_stop_seq) {
            if (!utf8_pending.empty()) {
                const std::string rep = "\xEF\xBF\xBD";
                if (in_think) emit_piece(rep, true);
                else if (in_tool_call) (in_tool_args ? cur_call_args : cur_call_name) += rep;
                else feed_visible_piece(rep);
                utf8_pending.clear();
            }
            if (in_tool_call && !flush_current_tool_call()) client_alive = false;
            if (client_alive && !hit_stop_seq) {
                flush_stop_pending();
            }
        }
        if (!tool_calls_acc.empty() && std::string(finish_reason) == "stop") {
            finish_reason = "tool_calls";
        }

        auto t_tg1 = std::chrono::steady_clock::now();
        if (gen_cnt > 0 && eng.cur_pos() >= 16) eng.save_prefix_checkpoint();
        double tg_ms = std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count();
        const int pp_total_n = (int)prompt_ids.size();
        const int pp_n = delta_n;
        const int pred_n = std::max(0, gen_cnt - 1);
        const double pp_tps = (double)pp_n / std::max(pp_ms / 1000.0, 1e-9);
        const double tg_tps = (double)pred_n / std::max(tg_ms / 1000.0, 1e-9);
        const auto& st = eng.stats();
        const NcKvResidentStats kv_rs = eng.kv_resident_stats(0);
        if (opts.kv_resident_stats && kv_rs.active) {
            nc_print_kv_resident_stats(kv_rs, "[nc-http]");
        }
        const double hit_pct = st.total_expert_lookups > 0
            ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
        const double mtp_pct = st.mtp_drafted > 0
            ? (100.0 * (double)st.mtp_accepted / (double)st.mtp_drafted) : 0.0;

        std::ostringstream tail;
        tail << "\"usage\":{\"prompt_tokens\":" << pp_total_n
             << ",\"completion_tokens\":" << gen_cnt
             << ",\"total_tokens\":" << (pp_total_n + gen_cnt)
             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}}"
             << ",\"timings\":{\"cache_n\":" << cache_n << ",\"prompt_n\":" << pp_n
             << ",\"prompt_ms\":" << pp_ms
             << ",\"prompt_per_second\":" << pp_tps
             << ",\"predicted_n\":" << pred_n
             << ",\"predicted_ms\":" << tg_ms
             << ",\"predicted_per_second\":" << tg_tps
             << ",\"vram_hit_pct\":" << hit_pct
             << ",\"mtp_accept_pct\":" << mtp_pct;
        if (kv_rs.active) {
            tail << ",\"kv_resident_selected\":" << kv_rs.rows_selected
                 << ",\"kv_resident_hits\":" << kv_rs.hits
                 << ",\"kv_resident_misses\":" << kv_rs.misses
                 << ",\"kv_resident_bytes_copied\":" << kv_rs.bytes_copied
                 << ",\"kv_resident_pinned_bytes\":" << kv_rs.pinned_bytes
                 << ",\"kv_resident_total_pinned_bytes\":" << kv_rs.total_pinned_bytes
                 << ",\"kv_resident_total_reserved_bytes\":" << kv_rs.total_reserved_bytes;
        }
        tail << "}";

        if (stream) {
            if (client_alive) {
                std::ostringstream fin;
                fin << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    << created_ts << ",\"model\":\"" << json_escape(model_id)
                    << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}],"
                    << tail.str() << "}\n\ndata: [DONE]\n\n";
                send_str(cli, fin.str());
            }
        } else {
            std::ostringstream body;
            body << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"created\":"
                 << created_ts << ",\"model\":\"" << json_escape(model_id)
                 << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
            if (content_acc.empty() && !tool_calls_acc.empty()) {
                body << "null";
            } else {
                body << "\"" << json_escape(content_acc) << "\"";
            }
            if (!reasoning_acc.empty()) {
                body << ",\"reasoning_content\":\"" << json_escape(reasoning_acc) << "\"";
            }
            if (!tool_calls_acc.empty()) {
                body << ",\"tool_calls\":[";
                for (size_t i = 0; i < tool_calls_acc.size(); ++i) {
                    if (i > 0) body << ',';
                    body << "{\"id\":\"" << json_escape(tool_calls_acc[i].id)
                         << "\",\"type\":\"function\",\"function\":{\"name\":\""
                         << json_escape(tool_calls_acc[i].name) << "\",\"arguments\":\""
                         << json_escape(tool_calls_acc[i].arguments) << "\"}}";
                }
                body << "]";
            }
            body << "},\"finish_reason\":\"" << finish_reason << "\"}]," << tail.str() << "}";
            send_json_response(cli, 200, "OK", body.str(), cors_hdrs);
        }

        if (kv_rs.active) {
            const double kv_hp = kv_rs.rows_selected > 0
                ? (100.0 * (double)kv_rs.hits / (double)kv_rs.rows_selected) : 0.0;
            std::fprintf(stderr,
                "[nc-http] #%llu %s pp=%d (%.1f tok/s) tg=%d (%.2f tok/s) hit=%.1f%% mtp=%.1f%% kv_res=%llu/%llu (%.1f%%, %.2f MiB) finish=%s\n",
                (unsigned long long)req_counter, stream ? "SSE" : "JSON",
                pp_n, pp_tps, gen_cnt, tg_tps, hit_pct, mtp_pct,
                (unsigned long long)kv_rs.hits, (unsigned long long)kv_rs.rows_selected,
                kv_hp, (double)kv_rs.bytes_copied / (1024.0 * 1024.0), finish_reason);
        } else {
            std::fprintf(stderr,
                "[nc-http] #%llu %s pp=%d (%.1f tok/s) tg=%d (%.2f tok/s) hit=%.1f%% mtp=%.1f%% finish=%s\n",
                (unsigned long long)req_counter, stream ? "SSE" : "JSON",
                pp_n, pp_tps, gen_cnt, tg_tps, hit_pct, mtp_pct, finish_reason);
        }
        std::fflush(stderr);
        nc_close_sock(cli);
        eng.save_expert_profile(60.0);
    }

    nc_close_sock(srv);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

} // namespace strata::nemochonk
