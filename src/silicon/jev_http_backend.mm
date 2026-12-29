#include "silicon/jev_http_backend.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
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

bool JevHttpSessionTransport::post(const HttpTransportRequest& req, HttpTransportResponse& res) {
  res = HttpTransportResponse{};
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
