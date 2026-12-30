#include "silicon/jev_http_backend.h"

#import <Foundation/Foundation.h>

#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

/// One delegate per request: buffers the body, enforces the size cap and refuses any
/// redirect that would change host or scheme.
@interface BTJevSessionDelegate : NSObject <NSURLSessionDataDelegate>
@property (nonatomic, strong) NSMutableData* buffer;
@property (nonatomic, strong) NSHTTPURLResponse* response;
@property (nonatomic, strong) NSError* error;
@property (nonatomic, strong) dispatch_semaphore_t doneSemaphore;
@property (nonatomic, assign) NSUInteger maxBytes;
@property (nonatomic, assign) BOOL tooLarge;
@property (nonatomic, assign) BOOL redirectRefused;
@property (nonatomic, copy) NSString* expectedHost;
@property (nonatomic, copy) NSString* expectedScheme;
@end

@implementation BTJevSessionDelegate

- (instancetype)init {
  self = [super init];
  if (self != nil) {
    _buffer = [NSMutableData data];
    _maxBytes = 4u * 1024u * 1024u;
  }
  return self;
}

- (void)URLSession:(NSURLSession*)session
          dataTask:(NSURLSessionDataTask*)dataTask
    didReceiveResponse:(NSURLResponse*)response
     completionHandler:(void (^)(NSURLSessionResponseDisposition))completionHandler {
  (void)session;
  (void)dataTask;
  if ([response isKindOfClass:[NSHTTPURLResponse class]]) {
    self.response = (NSHTTPURLResponse*)response;
  }
  const long long announced = response.expectedContentLength;
  if (announced > 0 && (unsigned long long)announced > (unsigned long long)self.maxBytes) {
    self.tooLarge = YES;
    completionHandler(NSURLSessionResponseCancel);
    return;
  }
  completionHandler(NSURLSessionResponseAllow);
}

- (void)URLSession:(NSURLSession*)session dataTask:(NSURLSessionDataTask*)dataTask didReceiveData:(NSData*)data {
  (void)session;
  if (self.tooLarge) return;
  if (self.buffer.length + data.length > self.maxBytes) {
    self.tooLarge = YES;
    [dataTask cancel];
    return;
  }
  [self.buffer appendData:data];
}

- (void)URLSession:(NSURLSession*)session
                      task:(NSURLSessionTask*)task
    willPerformHTTPRedirection:(NSHTTPURLResponse*)response
                    newRequest:(NSURLRequest*)request
             completionHandler:(void (^)(NSURLRequest*))completionHandler {
  (void)session;
  (void)task;
  (void)response;
  NSString* host = request.URL.host;
  NSString* scheme = request.URL.scheme;
  const BOOL sameHost = host != nil && self.expectedHost != nil &&
                        [host caseInsensitiveCompare:self.expectedHost] == NSOrderedSame;
  const BOOL sameScheme = scheme != nil && self.expectedScheme != nil &&
                          [scheme caseInsensitiveCompare:self.expectedScheme] == NSOrderedSame;
  if (sameHost && sameScheme) {
    completionHandler(request);
    return;
  }
  // SAFETY: a cross-host or downgraded redirect would forward the bearer token; refuse it and
  // SAFETY: let the caller treat the redirect response as a transport failure.
  self.redirectRefused = YES;
  completionHandler(nil);
}

- (void)URLSession:(NSURLSession*)session task:(NSURLSessionTask*)task didCompleteWithError:(NSError*)error {
  (void)session;
  (void)task;
  self.error = error;
  dispatch_semaphore_signal(self.doneSemaphore);
}

@end

namespace {

std::string ns_string(NSString* value) {
  if (value == nil) return std::string();
  const char* utf8 = value.UTF8String;
  return utf8 == nullptr ? std::string() : std::string(utf8);
}

}  // namespace

namespace bt {
namespace {

std::string lowered(std::string text) {
  for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return text;
}

/// WHY: App Transport Security refuses plain http:// to any non-localhost host, so the
/// WHY: http:// path is spoken over a POSIX socket while https:// keeps NSURLSession and
/// WHY: its TLS 1.2+ stack; no NSAllowsArbitraryLoads, no weakened ATS, no new link deps.
constexpr int kMaxSameOriginRedirects = 3;
/// Upper bound for one response header block; a peer that never terminates its headers is cut.
constexpr std::size_t kMaxResponseHeaderBytes = 64u * 1024u;
/// Interim 1xx blocks (100 Continue, 103 Early Hints) are discarded; a flood is a violation.
constexpr int kMaxInterimResponses = 8;

/// An absolute http:// URL split into the pieces a raw HTTP/1.1 request needs.
struct PlainUrl {
  std::string scheme;
  std::string host;
  std::string port;
  std::string target;
};

/// Splits scheme, host, port and request target out of a URL without any Apple framework.
bool parse_http_url(const std::string& url, PlainUrl& out, std::string& err) {
  out = PlainUrl{};
  for (const char c : url) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (u <= 0x20 || u == 0x7f) {
      err = "request URL contains whitespace or a control character";
      return false;
    }
  }
  const std::size_t scheme_end = url.find("://");
  if (scheme_end == std::string::npos || scheme_end == 0) {
    err = "request URL is not a valid http(s) URL";
    return false;
  }
  out.scheme = lowered(url.substr(0, scheme_end));
  if (out.scheme != "http" && out.scheme != "https") {
    err = "request URL scheme must be http or https";
    return false;
  }
  const std::string rest = url.substr(scheme_end + 3);
  const std::size_t authority_end = rest.find_first_of("/?#");
  const std::string authority =
      authority_end == std::string::npos ? rest : rest.substr(0, authority_end);
  const std::string tail =
      authority_end == std::string::npos ? std::string() : rest.substr(authority_end);
  out.target = tail.empty() ? std::string("/") : (tail[0] == '/' ? tail : "/" + tail);
  if (authority.empty()) {
    err = "request URL has no host";
    return false;
  }
  if (authority.find('@') != std::string::npos) {
    err = "request URL must not embed credentials";
    return false;
  }
  std::string host;
  std::string port;
  if (authority[0] == '[') {
    const std::size_t close = authority.find(']');
    if (close == std::string::npos) {
      err = "request URL has an unterminated IPv6 host";
      return false;
    }
    host = authority.substr(1, close - 1);
    const std::string after = authority.substr(close + 1);
    if (!after.empty()) {
      if (after[0] != ':') {
        err = "request URL has an invalid host";
        return false;
      }
      port = after.substr(1);
    }
  } else {
    const std::size_t colon = authority.find(':');
    host = colon == std::string::npos ? authority : authority.substr(0, colon);
    if (colon != std::string::npos) port = authority.substr(colon + 1);
  }
  if (host.empty()) {
    err = "request URL has no host";
    return false;
  }
  if (port.empty()) port = "80";
  for (const char c : port) {
    if (c < '0' || c > '9') {
      err = "request URL port '" + port + "' is not a decimal number";
      return false;
    }
  }
  out.host = lowered(host);
  out.port = port;
  return true;
}

std::string host_header(const PlainUrl& url) {
  std::string out = url.host.find(':') != std::string::npos ? "[" + url.host + "]" : url.host;
  if (url.port != "80") out += ":" + url.port;
  return out;
}

/// Resolves a Location value (absolute URL, absolute path or relative path) against the
/// current target, so a same-origin redirect can be recognised without Apple URL parsing.
bool resolve_location(const PlainUrl& base, const std::string& location, PlainUrl& out,
                      std::string& err) {
  if (location.empty()) {
    err = "the Location header is empty";
    return false;
  }
  for (const char c : location) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (u <= 0x20 || u == 0x7f) {
      err = "the Location header contains whitespace or a control character";
      return false;
    }
  }
  if (location.find("://") != std::string::npos) {
    if (!parse_http_url(location, out, err)) {
      err = "the Location header is not a valid URL";
      return false;
    }
    return true;
  }
  out = base;
  if (location[0] == '/') {
    out.target = location;
    return true;
  }
  const std::size_t slash = base.target.rfind('/');
  out.target = (slash == std::string::npos ? std::string("/") : base.target.substr(0, slash + 1)) +
               location;
  return true;
}

/// One complete HTTP/1.1 response: status, decoded body and the redirect target if any.
struct HopResult {
  long status = 0;
  std::string body;
  std::string location;
};

enum class ParseState { NeedMore, Done, Failed };

/// Decodes a chunked body prefix; true only once the terminal chunk has been consumed.
/// SAFETY: the declared chunk size is checked against the cap before its bytes are awaited,
/// SAFETY: so an oversized chunk is refused without ever buffering it.
ParseState decode_chunked(const std::string& data, std::size_t pos, std::size_t cap,
                          std::string& body, bool& too_large, std::string& err) {
  body.clear();
  too_large = false;
  for (;;) {
    const std::size_t line_end = data.find("\r\n", pos);
    if (line_end == std::string::npos) {
      err = "mid chunk header";
      return ParseState::NeedMore;
    }
    std::string line = data.substr(pos, line_end - pos);
    const std::size_t semi = line.find(';');
    if (semi != std::string::npos) line = line.substr(0, semi);
    unsigned long long size = 0;
    bool digits = false;
    for (const char c : line) {
      if (c == ' ' || c == '\t') continue;
      unsigned digit = 0;
      if (c >= '0' && c <= '9') {
        digit = static_cast<unsigned>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        digit = static_cast<unsigned>(c - 'a') + 10u;
      } else if (c >= 'A' && c <= 'F') {
        digit = static_cast<unsigned>(c - 'A') + 10u;
      } else {
        err = "chunk size line is not hexadecimal";
        return ParseState::Failed;
      }
      size = size * 16ull + digit;
      digits = true;
      if (size > (1ull << 40)) {
        err = "chunk size line is out of range";
        return ParseState::Failed;
      }
    }
    if (!digits) {
      err = "chunk size line is empty";
      return ParseState::Failed;
    }
    pos = line_end + 2;
    if (size == 0) {
      if (pos + 2 > data.size()) {
        err = "after the last chunk";
        return ParseState::NeedMore;
      }
      if (data.compare(pos, 2, "\r\n") == 0) return ParseState::Done;
      if (data.find("\r\n\r\n", pos) == std::string::npos) {
        err = "inside the chunked trailers";
        return ParseState::NeedMore;
      }
      return ParseState::Done;
    }
    if (body.size() + size > cap) {
      too_large = true;
      err = "response body exceeded " + std::to_string(cap) + " bytes";
      return ParseState::Failed;
    }
    if (data.size() - pos < size + 2) {
      err = "mid chunk body";
      return ParseState::NeedMore;
    }
    body.append(data, pos, static_cast<std::size_t>(size));
    pos += static_cast<std::size_t>(size);
    if (data.compare(pos, 2, "\r\n") != 0) {
      err = "chunk does not end with CRLF";
      return ParseState::Failed;
    }
    pos += 2;
  }
}

std::string build_plain_request(const HttpTransportRequest& req, const PlainUrl& url) {
  std::string out;
  out += "POST " + url.target + " HTTP/1.1\r\n";
  out += "Host: " + host_header(url) + "\r\n";
  out += "Content-Type: application/json\r\n";
  out += "Accept: application/json\r\n";
  if (!req.bearer_token.empty()) out += "Authorization: Bearer " + req.bearer_token + "\r\n";
  out += "Content-Length: " + std::to_string(req.body.size()) + "\r\n";
  out += "Connection: close\r\n\r\n";
  out += req.body;
  return out;
}

/// One plain-http POST exchange: a POSIX socket with an exact deadline across connect, send
/// and receive, a hard response cap and the same error taxonomy as the NSURLSession path.
class PlainHttpTransport {
 public:
  bool post(const HttpTransportRequest& req, HttpTransportResponse& res);

 private:
  bool fail(const char* code, const std::string& message);
  const char* read_failure_code() const;
  int remaining_ms() const;
  int wait_for(int fd, short events, std::string& err);
  int connect_socket(std::string& err);
  bool send_all(const std::string& data, std::string& err);
  int read_more(std::string& err);
  ParseState parse_response(HopResult& hop, std::string& err, const char*& code);
  bool exchange(HopResult& hop, std::string& err, const char*& code);

  const HttpTransportRequest* req_ = nullptr;
  HttpTransportResponse* res_ = nullptr;
  PlainUrl url_;
  std::chrono::steady_clock::time_point deadline_{};
  std::size_t cap_ = 0;
  int timeout_ms_ = 0;
  int fd_ = -1;
  std::string raw_;
  bool eof_ = false;
  bool timed_out_ = false;
  bool too_large_ = false;
};

bool PlainHttpTransport::fail(const char* code, const std::string& message) {
  res_->ok = false;
  res_->status = 0;
  // WHY: a failed post carries no body, so a partial timeout or over-cap prefix can never be
  // WHY: mistaken for a complete decision by a caller that only reads res.body.
  res_->body.clear();
  res_->error_code = code;
  // SAFETY: every failure text is redacted, so an error can never echo the bearer token.
  res_->error = redact_secret(message, req_->bearer_token);
  return false;
}

const char* PlainHttpTransport::read_failure_code() const {
  if (timed_out_) return "TIMEOUT";
  if (too_large_) return "TOO_LARGE";
  return "TRANSPORT";
}

int PlainHttpTransport::remaining_ms() const {
  const auto now = std::chrono::steady_clock::now();
  if (now >= deadline_) return 0;
  const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline_ - now).count();
  return left > 0 ? static_cast<int>(left) : 1;
}

/// Waits for readiness; 1 ready, 0 deadline expired (err set), -1 poll failure (err set).
int PlainHttpTransport::wait_for(int fd, short events, std::string& err) {
  for (;;) {
    const int left = remaining_ms();
    if (left <= 0) {
      timed_out_ = true;
      err = "no response within " + std::to_string(timeout_ms_) + " ms";
      return 0;
    }
    struct pollfd entry;
    entry.fd = fd;
    entry.events = events;
    entry.revents = 0;
    const int ready = ::poll(&entry, 1, left);
    if (ready > 0) return 1;
    if (ready == 0) {
      timed_out_ = true;
      err = "no response within " + std::to_string(timeout_ms_) + " ms";
      return 0;
    }
    if (errno == EINTR) continue;
    err = std::string("poll failed: ") + std::strerror(errno);
    return -1;
  }
}

/// Resolves the host through getaddrinfo (IPv4, IPv6 and names, LAN and Tailscale included)
/// and connects non-blocking inside the shared deadline.
int PlainHttpTransport::connect_socket(std::string& err) {
  struct addrinfo hints;
  std::memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;
  struct addrinfo* list = nullptr;
  const int resolved = ::getaddrinfo(url_.host.c_str(), url_.port.c_str(), &hints, &list);
  if (resolved != 0 || list == nullptr) {
    err = "cannot resolve host '" + url_.host + "': " + std::string(::gai_strerror(resolved));
    return -1;
  }
  std::string last_err = "host '" + url_.host + "' has no usable address";
  for (struct addrinfo* entry = list; entry != nullptr; entry = entry->ai_next) {
    const int fd = ::socket(entry->ai_family, entry->ai_socktype, entry->ai_protocol);
    if (fd < 0) {
      last_err = std::string("socket: ") + std::strerror(errno);
      continue;
    }
    // SAFETY: SO_NOSIGPIPE turns a peer close during send into EPIPE instead of SIGPIPE
    // SAFETY: (MSG_NOSIGNAL does not exist on macOS), so a dropped peer never kills the CLI.
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    int connected = ::connect(fd, entry->ai_addr, entry->ai_addrlen);
    if (connected != 0 && errno == EINPROGRESS) {
      std::string wait_err;
      const int ready = wait_for(fd, POLLOUT, wait_err);
      if (ready == 0) {
        ::close(fd);
        ::freeaddrinfo(list);
        err = wait_err;
        return -1;
      }
      if (ready < 0) {
        last_err = wait_err;
        ::close(fd);
        continue;
      }
      int so_error = 0;
      socklen_t length = sizeof(so_error);
      if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_error, &length) != 0 || so_error != 0) {
        last_err = std::string("connect: ") +
                   std::strerror(so_error != 0 ? so_error : errno);
        ::close(fd);
        continue;
      }
      connected = 0;
    }
    if (connected != 0) {
      last_err = std::string("connect: ") + std::strerror(errno);
      ::close(fd);
      continue;
    }
    ::freeaddrinfo(list);
    return fd;
  }
  ::freeaddrinfo(list);
  err = last_err;
  return -1;
}

bool PlainHttpTransport::send_all(const std::string& data, std::string& err) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t written = ::send(fd_, data.data() + sent, data.size() - sent, 0);
    if (written > 0) {
      sent += static_cast<std::size_t>(written);
      continue;
    }
    if (written < 0 && errno == EINTR) continue;
    if (written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      if (wait_for(fd_, POLLOUT, err) <= 0) return false;
      continue;
    }
    err = std::string("send failed: ") + std::strerror(written == 0 ? EPIPE : errno);
    return false;
  }
  return true;
}

/// Reads one more chunk into raw_; 1 data appended, 0 connection closed, -1 failure (err set).
int PlainHttpTransport::read_more(std::string& err) {
  char buffer[16384];
  for (;;) {
    const ssize_t got = ::recv(fd_, buffer, sizeof(buffer), 0);
    if (got > 0) {
      raw_.append(buffer, static_cast<std::size_t>(got));
      // SAFETY: a response that never yields a usable framing can never grow the buffer past
      // SAFETY: the cap plus one header block, so the exchange aborts as TOO_LARGE.
      if (raw_.size() > cap_ + kMaxResponseHeaderBytes + 4096u) {
        too_large_ = true;
        err = "response body exceeded " + std::to_string(cap_) + " bytes";
        return -1;
      }
      return 1;
    }
    if (got == 0) return 0;
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      if (wait_for(fd_, POLLIN, err) <= 0) return -1;
      continue;
    }
    err = std::string("recv failed: ") + std::strerror(errno);
    return -1;
  }
}

ParseState PlainHttpTransport::parse_response(HopResult& hop, std::string& err, const char*& code) {
  hop = HopResult{};
  std::size_t cursor = 0;
  int interim = 0;
  for (;;) {
    const std::size_t header_end = raw_.find("\r\n\r\n", cursor);
    if (header_end == std::string::npos) {
      if (raw_.size() - cursor > kMaxResponseHeaderBytes) {
        err = "response headers exceeded " + std::to_string(kMaxResponseHeaderBytes) + " bytes";
        code = "TRANSPORT";
        return ParseState::Failed;
      }
      err = "before the response headers arrived";
      return ParseState::NeedMore;
    }
    const std::size_t first_end = raw_.find("\r\n", cursor);
    const std::size_t status_line_end =
        (first_end == std::string::npos || first_end > header_end) ? header_end : first_end;
    const std::string status_line = raw_.substr(cursor, status_line_end - cursor);
    if (status_line.compare(0, 5, "HTTP/") != 0) {
      err = "response status line is not HTTP/1.x";
      code = "TRANSPORT";
      return ParseState::Failed;
    }
    const std::size_t space = status_line.find(' ');
    if (space == std::string::npos) {
      err = "response status line carries no status code";
      code = "TRANSPORT";
      return ParseState::Failed;
    }
    long status = std::strtol(status_line.c_str() + space + 1, nullptr, 10);
    if (status < 100 || status > 999) {
      err = "response status code is out of range";
      code = "TRANSPORT";
      return ParseState::Failed;
    }
    bool chunked = false;
    bool has_length = false;
    unsigned long long announced_length = 0;
    std::string location;
    std::size_t pos = status_line_end >= header_end ? header_end : status_line_end + 2;
    while (pos < header_end) {
      const std::size_t next = raw_.find("\r\n", pos);
      const std::size_t stop = (next == std::string::npos || next > header_end) ? header_end : next;
      const std::string line = raw_.substr(pos, stop - pos);
      pos = stop + 2;
      const std::string lower = lowered(line);
      if (lower.compare(0, 15, "content-length:") == 0) {
        unsigned long long value = 0;
        bool digits = false;
        bool malformed = false;
        for (std::size_t i = 15; i < line.size(); ++i) {
          const char c = line[i];
          if (c >= '0' && c <= '9') {
            value = value * 10ull + static_cast<unsigned long long>(c - '0');
            digits = true;
          } else if (c == ' ' || c == '\t') {
            continue;
          } else {
            malformed = true;
            break;
          }
        }
        if (malformed || !digits) {
          err = "response Content-Length is not a decimal number";
          code = "TRANSPORT";
          return ParseState::Failed;
        }
        has_length = true;
        announced_length = value;
      } else if (lower.compare(0, 18, "transfer-encoding:") == 0) {
        if (lower.substr(18).find("chunked") != std::string::npos) chunked = true;
      } else if (lower.compare(0, 9, "location:") == 0) {
        std::size_t start = 9;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
        std::size_t end = line.size();
        while (end > start && (line[end - 1] == ' ' || line[end - 1] == '\t')) --end;
        location = line.substr(start, end - start);
      }
    }
    if (status >= 100 && status <= 199) {
      // WHY: an interim block carries no body and restarts header parsing, so the framing
      // WHY: headers read before it must not be reused for the final response.
      if (++interim > kMaxInterimResponses) {
        err = "too many interim 1xx responses";
        code = "TRANSPORT";
        return ParseState::Failed;
      }
      cursor = header_end + 4;
      continue;
    }
    const std::size_t body_at = header_end + 4;
    if (status >= 300 && status <= 399 && !location.empty()) {
      hop.status = status;
      hop.location = location;
      return ParseState::Done;
    }
    if (chunked) {
      bool too_large = false;
      std::string chunk_err;
      const ParseState state =
          decode_chunked(raw_, body_at, cap_, hop.body, too_large, chunk_err);
      if (state == ParseState::Failed) {
        err = chunk_err;
        code = too_large ? "TOO_LARGE" : "TRANSPORT";
        return ParseState::Failed;
      }
      if (state == ParseState::NeedMore) {
        err = chunk_err;
        return ParseState::NeedMore;
      }
      hop.status = status;
      return ParseState::Done;
    }
    if (has_length) {
      // SAFETY: an announced body over the cap aborts before any of it is buffered, the same
      // SAFETY: early refusal the NSURLSession delegate applies in didReceiveResponse.
      if (announced_length > cap_) {
        err = "response body exceeded " + std::to_string(cap_) + " bytes";
        code = "TOO_LARGE";
        return ParseState::Failed;
      }
      if (raw_.size() - body_at < announced_length) {
        err = "before the announced Content-Length body arrived";
        return ParseState::NeedMore;
      }
      hop.status = status;
      hop.body = raw_.substr(body_at, static_cast<std::size_t>(announced_length));
      return ParseState::Done;
    }
    if (raw_.size() - body_at > cap_) {
      err = "response body exceeded " + std::to_string(cap_) + " bytes";
      code = "TOO_LARGE";
      return ParseState::Failed;
    }
    hop.status = status;
    hop.body = raw_.substr(body_at);
    if (eof_) return ParseState::Done;
    err = "until the connection closed";
    return ParseState::NeedMore;
  }
}

bool PlainHttpTransport::exchange(HopResult& hop, std::string& err, const char*& code) {
  raw_.clear();
  eof_ = false;
  fd_ = connect_socket(err);
  if (fd_ < 0) {
    code = read_failure_code();
    return false;
  }
  if (!send_all(build_plain_request(*req_, url_), err)) {
    code = read_failure_code();
    ::close(fd_);
    fd_ = -1;
    return false;
  }
  for (;;) {
    std::string parse_err;
    const char* parse_code = "TRANSPORT";
    const ParseState state = parse_response(hop, parse_err, parse_code);
    if (state == ParseState::Done) {
      ::close(fd_);
      fd_ = -1;
      return true;
    }
    if (state == ParseState::Failed) {
      err = parse_err;
      code = parse_code;
      ::close(fd_);
      fd_ = -1;
      return false;
    }
    if (eof_) {
      err = "connection closed " + parse_err;
      code = "TRANSPORT";
      ::close(fd_);
      fd_ = -1;
      return false;
    }
    const int got = read_more(parse_err);
    if (got < 0) {
      err = parse_err;
      code = read_failure_code();
      ::close(fd_);
      fd_ = -1;
      return false;
    }
    if (got == 0) eof_ = true;
  }
}

bool PlainHttpTransport::post(const HttpTransportRequest& req, HttpTransportResponse& res) {
  req_ = &req;
  res_ = &res;
  res = HttpTransportResponse{};
  timeout_ms_ = req.timeout_ms > 0 ? req.timeout_ms : kDefaultDecisionTimeoutMs;
  cap_ = req.max_response_bytes > 0 ? req.max_response_bytes : kMaxJevResponseBytes;
  deadline_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_);
  std::string err;
  if (!parse_http_url(req.url, url_, err)) return fail("URL", err);
  if (url_.scheme != "http") return fail("URL", "request URL scheme must be http or https");

  for (int hop = 0; hop <= kMaxSameOriginRedirects; ++hop) {
    HopResult result;
    const char* code = "TRANSPORT";
    err.clear();
    if (!exchange(result, err, code)) return fail(code, err);
    if (result.status < 300 || result.status > 399 || result.location.empty()) {
      res.ok = true;
      res.error_code.clear();
      res.error.clear();
      res.status = result.status;
      res.body = std::move(result.body);
      return true;
    }
    PlainUrl target;
    if (!resolve_location(url_, result.location, target, err)) {
      return fail("TRANSPORT", "redirect refused: " + err);
    }
    if (target.scheme != url_.scheme || target.host != url_.host || target.port != url_.port) {
      // SAFETY: a cross-host, cross-port or scheme-downgraded redirect would forward the
      // SAFETY: bearer token, so it is refused and reported as a transport failure.
      return fail("TRANSPORT",
                  "redirect refused: host or scheme changed, the bearer token is never forwarded");
    }
    if (hop == kMaxSameOriginRedirects) {
      return fail("TRANSPORT", "redirect refused: too many same-origin redirects");
    }
    // WHY: a same-origin redirect keeps the decision POST a POST, so the body is re-sent to
    // WHY: the same host and port only after the origin check above succeeded.
    url_.target = target.target;
  }
  return fail("TRANSPORT", "redirect refused: too many same-origin redirects");
}

}  // namespace
}  // namespace bt

namespace bt {

bool JevHttpSessionTransport::post(const HttpTransportRequest& req, HttpTransportResponse& res) {
  res = HttpTransportResponse{};
  {
    const std::size_t scheme_end = req.url.find("://");
    const std::string scheme =
        scheme_end == std::string::npos ? std::string() : lowered(req.url.substr(0, scheme_end));
    if (scheme == "http") {
      // WHY: ATS refuses plain http:// to every non-localhost host, so only https:// uses
      // WHY: NSURLSession below and plain http:// goes through the POSIX HTTP/1.1 path.
      PlainHttpTransport plain;
      return plain.post(req, res);
    }
  }
  @autoreleasepool {
    NSString* url_string = [NSString stringWithUTF8String:req.url.c_str()];
    NSURL* url = url_string != nil ? [NSURL URLWithString:url_string] : nil;
    if (url == nil || url.scheme == nil || url.host == nil || url.host.length == 0) {
      res.ok = false;
      res.error_code = "URL";
      res.error = "request URL is not a valid http(s) URL";
      return false;
    }
    NSString* scheme = url.scheme.lowercaseString;
    if (!([scheme isEqualToString:@"http"] || [scheme isEqualToString:@"https"])) {
      res.ok = false;
      res.error_code = "URL";
      res.error = "request URL scheme must be http or https";
      return false;
    }

    const int timeout_ms = req.timeout_ms > 0 ? req.timeout_ms : kDefaultDecisionTimeoutMs;
    const double timeout_seconds = std::max(1.0, double(timeout_ms) / 1000.0);
    const std::size_t max_bytes =
        req.max_response_bytes > 0 ? req.max_response_bytes : kMaxJevResponseBytes;

    NSURLSessionConfiguration* configuration = [NSURLSessionConfiguration ephemeralSessionConfiguration];
    configuration.timeoutIntervalForRequest = timeout_seconds;
    configuration.timeoutIntervalForResource = timeout_seconds;
    configuration.HTTPShouldSetCookies = NO;
    configuration.HTTPCookieAcceptPolicy = NSHTTPCookieAcceptPolicyNever;
    configuration.URLCredentialStorage = nil;
    configuration.URLCache = nil;
    configuration.requestCachePolicy = NSURLRequestReloadIgnoringLocalAndRemoteCacheData;

    BTJevSessionDelegate* delegate = [[BTJevSessionDelegate alloc] init];
    delegate.maxBytes = (NSUInteger)max_bytes;
    delegate.expectedHost = url.host;
    delegate.expectedScheme = url.scheme;
    delegate.doneSemaphore = dispatch_semaphore_create(0);

    NSURLSession* session = [NSURLSession sessionWithConfiguration:configuration
                                                          delegate:delegate
                                                     delegateQueue:nil];
    NSMutableURLRequest* request = [NSMutableURLRequest requestWithURL:url];
    request.HTTPMethod = @"POST";
    request.timeoutInterval = timeout_seconds;
    [request setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
    [request setValue:@"application/json" forHTTPHeaderField:@"Accept"];
    if (!req.bearer_token.empty()) {
      NSString* token = [NSString stringWithUTF8String:req.bearer_token.c_str()];
      if (token != nil) {
        [request setValue:[@"Bearer " stringByAppendingString:token]
       forHTTPHeaderField:@"Authorization"];
      }
    }
    request.HTTPBody = [NSData dataWithBytes:req.body.data() length:req.body.size()];

    NSURLSessionDataTask* task = [session dataTaskWithRequest:request];
    [task resume];

    // WHY: wait on the deadline explicitly instead of relying on the session timeout alone, so a
    // WHY: sub-second BLAZINGTABLE_DECIDE_TIMEOUT_MS bound is honoured exactly; the cancel still
    // WHY: delivers didCompleteWithError so the delegate stops touching the buffer.
    const dispatch_time_t deadline =
        dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeout_ms * NSEC_PER_MSEC);
    const bool signalled = dispatch_semaphore_wait(delegate.doneSemaphore, deadline) == 0;
    bool timed_out = false;
    if (!signalled) {
      timed_out = true;
      [task cancel];
      dispatch_semaphore_wait(delegate.doneSemaphore,
                              dispatch_time(DISPATCH_TIME_NOW, (int64_t)2000 * NSEC_PER_MSEC));
    }
    [session finishTasksAndInvalidate];

    if (timed_out) {
      res.ok = false;
      res.error_code = "TIMEOUT";
      res.error = "no response within " + std::to_string(timeout_ms) + " ms";
      return false;
    }
    if (delegate.tooLarge) {
      res.ok = false;
      res.error_code = "TOO_LARGE";
      res.error = "response body exceeded " + std::to_string(max_bytes) + " bytes";
      return false;
    }
    if (delegate.redirectRefused) {
      res.ok = false;
      res.error_code = "TRANSPORT";
      res.error = "redirect refused: host or scheme changed, the bearer token is never forwarded";
      return false;
    }
    NSError* error = delegate.error;
    if (error != nil) {
      res.ok = false;
      res.error_code = "TRANSPORT";
      const std::string description = ns_string(error.localizedDescription);
      res.error = description.empty() ? ("NSURLError " + std::to_string(error.code)) : description;
      return false;
    }
    if (delegate.response == nil) {
      res.ok = false;
      res.error_code = "TRANSPORT";
      res.error = "session finished without an HTTP response";
      return false;
    }
    res.ok = true;
    res.error_code.clear();
    res.error.clear();
    res.status = (long)delegate.response.statusCode;
    res.body = std::string(static_cast<const char*>(delegate.buffer.bytes), delegate.buffer.length);
    return true;
  }
}

std::unique_ptr<DecisionHttpTransport> make_default_decision_http_transport() {
  return std::make_unique<JevHttpSessionTransport>();
}

}  // namespace bt
