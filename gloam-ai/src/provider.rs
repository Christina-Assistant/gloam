//! Provider bridge: talk to an OpenAI-compatible `/chat/completions` endpoint.
//!
//! The built-in transport is plain HTTP/1.1 over `std::net::TcpStream` so `gloam-ai`
//! stays dependency-free. That covers a local Vesper API
//! (`http://127.0.0.1:8000/v1`, the default). HTTPS endpoints are rejected with a
//! clear error; put a local HTTPS-to-HTTP proxy (or use `VESPER_BACKEND=openai`-style
//! relay) in front of them.

use crate::json::Json;
use std::fmt;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    pub model: String,
    pub system: Option<String>,
    pub prompt: String,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
    /// Full conversation `(role, content)` pairs. When non-empty this is sent as the
    /// request `messages` and `system` / `prompt` are ignored.
    pub messages: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderError {
    InvalidUrl(String),
    UnsupportedScheme(String),
    Io(String),
    /// Non-2xx response.
    Http { status: u16, body: String },
    /// 2xx response that did not carry `choices[0].message.content`.
    Protocol(String),
}

impl fmt::Display for ProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProviderError::InvalidUrl(url) => write!(f, "invalid provider URL '{url}'"),
            ProviderError::UnsupportedScheme(url) => write!(
                f,
                "the built-in provider only supports http:// URLs (got '{url}'); use a local Vesper/HTTP proxy for HTTPS endpoints"
            ),
            ProviderError::Io(message) => write!(f, "provider I/O error: {message}"),
            ProviderError::Http { status, body } => {
                let preview: String = body.chars().take(300).collect();
                write!(f, "provider returned HTTP {status}: {preview}")
            }
            ProviderError::Protocol(message) => write!(f, "unexpected provider response: {message}"),
        }
    }
}

impl std::error::Error for ProviderError {}

pub trait Provider {
    fn complete(&self, request: &ChatRequest) -> Result<String, ProviderError>;
}

/// Settings for the optional AI bridge, typically from `gloam.toml`'s `[ai]`
/// section with environment variables as fallbacks.
#[derive(Debug, Clone, PartialEq)]
pub struct AiConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
    pub timeout: Duration,
    pub retries: u32,
    pub prompt_version: String,
}

impl Default for AiConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8000/v1".to_owned(),
            model: "vesper".to_owned(),
            api_key: None,
            temperature: Some(0.0),
            max_tokens: None,
            timeout: DEFAULT_TIMEOUT,
            retries: 2,
            prompt_version: "v1".to_owned(),
        }
    }
}

impl AiConfig {
    pub fn provider(&self) -> VesperProvider {
        VesperProvider::new(&self.base_url, self.api_key.clone())
            .with_timeout(self.timeout)
            .with_retries(self.retries)
    }

    pub fn request(&self, system: Option<String>, prompt: String) -> ChatRequest {
        ChatRequest {
            model: self.model.clone(),
            system,
            prompt,
            temperature: self.temperature,
            max_tokens: self.max_tokens,
            messages: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct VesperProvider {
    /// Base URL including the API prefix, e.g. `http://127.0.0.1:8000/v1`.
    pub base_url: String,
    pub api_key: Option<String>,
    pub timeout: Duration,
    /// Extra attempts after a retryable failure (I/O, HTTP 429 or 5xx).
    pub retries: u32,
}

impl VesperProvider {
    pub fn new(base_url: impl Into<String>, api_key: Option<String>) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: api_key.filter(|key| !key.trim().is_empty()),
            timeout: DEFAULT_TIMEOUT,
            retries: 0,
        }
    }

    /// Local Vesper API at `http://127.0.0.1:8000/v1`.
    pub fn local() -> Self {
        Self::new("http://127.0.0.1:8000/v1", None)
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_retries(mut self, retries: u32) -> Self {
        self.retries = retries;
        self
    }
}

impl Default for VesperProvider {
    fn default() -> Self {
        Self::local()
    }
}

fn retryable(error: &ProviderError) -> bool {
    match error {
        ProviderError::Io(_) => true,
        ProviderError::Http { status, .. } => *status == 429 || *status >= 500,
        _ => false,
    }
}

impl Provider for VesperProvider {
    fn complete(&self, request: &ChatRequest) -> Result<String, ProviderError> {
        let mut attempt = 0;
        loop {
            match post_chat(&self.base_url, self.api_key.as_deref(), self.timeout, request) {
                Err(error) if attempt < self.retries && retryable(&error) => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_millis(50 * u64::from(attempt)));
                }
                other => return other,
            }
        }
    }
}

/// Build the OpenAI-compatible chat completion payload.
pub fn chat_payload(request: &ChatRequest) -> String {
    let mut messages = Vec::new();
    if !request.messages.is_empty() {
        for (role, content) in &request.messages {
            messages.push(Json::object(vec![
                ("role", Json::str(role)),
                ("content", Json::str(content)),
            ]));
        }
    } else {
        if let Some(system) = &request.system {
            messages.push(Json::object(vec![
                ("role", Json::str("system")),
                ("content", Json::str(system)),
            ]));
        }
        messages.push(Json::object(vec![
            ("role", Json::str("user")),
            ("content", Json::str(&request.prompt)),
        ]));
    }
    let mut entries = vec![
        ("model", Json::str(&request.model)),
        ("messages", Json::Array(messages)),
        ("stream", Json::Bool(false)),
    ];
    if let Some(temperature) = request.temperature {
        entries.push(("temperature", Json::Float(temperature)));
    }
    if let Some(max_tokens) = request.max_tokens {
        entries.push(("max_tokens", Json::Int(max_tokens as i64)));
    }
    Json::object(entries).compact()
}

/// Parse the assistant message text out of a chat completion body.
pub fn extract_content(body: &str) -> Result<String, ProviderError> {
    let value = Json::parse(body).map_err(|e| ProviderError::Protocol(format!("invalid JSON: {e}")))?;
    value
        .get("choices")
        .and_then(Json::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"))
        .and_then(|message| message.get("content"))
        .and_then(Json::as_str)
        .map(str::to_owned)
        .ok_or_else(|| ProviderError::Protocol("missing choices[0].message.content".to_owned()))
}

fn post_chat(
    base_url: &str,
    api_key: Option<&str>,
    timeout: Duration,
    request: &ChatRequest,
) -> Result<String, ProviderError> {
    let (address, path, host_header, is_tls) = parse_url(base_url)?;
    let body = chat_payload(request);
    let mut head = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    if let Some(key) = api_key {
        head.push_str(&format!("Authorization: Bearer {key}\r\n"));
    }
    head.push_str("\r\n");

    let stream =
        TcpStream::connect(&address).map_err(|e| ProviderError::Io(format!("connect {address}: {e}")))?;
    stream
        .set_read_timeout(Some(timeout))
        .and_then(|_| stream.set_write_timeout(Some(timeout)))
        .map_err(|e| ProviderError::Io(e.to_string()))?;
    let mut stream = if is_tls {
        #[cfg(feature = "tls")]
        {
            let host_only = host_header.split(':').next().unwrap_or(&host_header).to_owned();
            let connector = native_tls::TlsConnector::new()
                .map_err(|e| ProviderError::Io(format!("TLS init: {e}")))?;
            let tls = connector
                .connect(&host_only, stream)
                .map_err(|e| ProviderError::Io(format!("TLS handshake with {host_only}: {e}")))?;
            Conn::Tls(tls)
        }
        #[cfg(not(feature = "tls"))]
        {
            return Err(ProviderError::UnsupportedScheme(base_url.trim_end_matches('/').to_owned()));
        }
    } else {
        Conn::Plain(stream)
    };
    stream
        .write_all(head.as_bytes())
        .and_then(|_| stream.write_all(body.as_bytes()))
        .and_then(|_| stream.flush())
        .map_err(|e| ProviderError::Io(format!("send request: {e}")))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| ProviderError::Io(format!("read response: {e}")))?;

    let split = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| ProviderError::Protocol("malformed HTTP response (no header terminator)".to_owned()))?;
    let head_text = String::from_utf8_lossy(&raw[..split]).into_owned();
    let mut lines = head_text.split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| ProviderError::Protocol(format!("malformed status line '{status_line}'")))?;
    let chunked = lines.any(|line| {
        let lower = line.to_ascii_lowercase();
        lower.starts_with("transfer-encoding:") && lower.contains("chunked")
    });
    let body_bytes = &raw[split + 4..];
    let body_text = if chunked {
        decode_chunked(body_bytes)?
    } else {
        String::from_utf8_lossy(body_bytes).into_owned()
    };

    if !(200..300).contains(&status) {
        return Err(ProviderError::Http {
            status,
            body: body_text,
        });
    }
    extract_content(&body_text)
}

/// Stream that may be plain TCP or TLS (with the optional `tls` feature).
enum Conn {
    Plain(TcpStream),
    #[cfg(feature = "tls")]
    Tls(native_tls::TlsStream<TcpStream>),
}

impl Read for Conn {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Conn::Plain(stream) => stream.read(buf),
            #[cfg(feature = "tls")]
            Conn::Tls(stream) => stream.read(buf),
        }
    }
}

impl Write for Conn {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Conn::Plain(stream) => stream.write(buf),
            #[cfg(feature = "tls")]
            Conn::Tls(stream) => stream.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Conn::Plain(stream) => stream.flush(),
            #[cfg(feature = "tls")]
            Conn::Tls(stream) => stream.flush(),
        }
    }
}

/// Split `http://` or `https://` (with the `tls` feature) into
/// (connect address, path, Host header, is_tls).
fn parse_url(base_url: &str) -> Result<(String, String, String, bool), ProviderError> {
    let url = base_url.trim_end_matches('/');
    let (rest, is_tls) = if let Some(rest) = url.strip_prefix("http://") {
        (rest, false)
    } else if let Some(rest) = url.strip_prefix("https://") {
        (rest, true)
    } else {
        return Err(ProviderError::InvalidUrl(base_url.to_owned()));
    };
    #[cfg(not(feature = "tls"))]
    if is_tls {
        return Err(ProviderError::UnsupportedScheme(url.to_owned()));
    }
    let (authority, prefix) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err(ProviderError::InvalidUrl(base_url.to_owned()));
    }
    let default_port = if is_tls { 443 } else { 80 };
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) if !port.is_empty() => {
            let port: u16 = port
                .parse()
                .map_err(|_| ProviderError::InvalidUrl(base_url.to_owned()))?;
            (host, port)
        }
        _ => (authority, default_port),
    };
    let host_header = if port == default_port {
        host.to_owned()
    } else {
        format!("{host}:{port}")
    };
    Ok((
        format!("{host}:{port}"),
        format!("{prefix}/chat/completions"),
        host_header,
        is_tls,
    ))
}

/// Split `http://host[:port][/prefix]` into (connect address, path, Host header).
#[cfg(test)]
fn parse_http_url(base_url: &str) -> Result<(String, String, String), ProviderError> {
    let url = base_url.trim_end_matches('/');
    if url.starts_with("https://") {
        return Err(ProviderError::UnsupportedScheme(url.to_owned()));
    }
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| ProviderError::InvalidUrl(base_url.to_owned()))?;
    let (authority, prefix) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err(ProviderError::InvalidUrl(base_url.to_owned()));
    }
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) if !port.is_empty() => {
            let port: u16 = port
                .parse()
                .map_err(|_| ProviderError::InvalidUrl(base_url.to_owned()))?;
            (host, port)
        }
        _ => (authority, 80),
    };
    let host_header = if port == 80 {
        host.to_owned()
    } else {
        format!("{host}:{port}")
    };
    let path = format!("{prefix}/chat/completions");
    Ok((format!("{host}:{port}"), path, host_header))
}

fn decode_chunked(mut bytes: &[u8]) -> Result<String, ProviderError> {
    let mut out = Vec::new();
    loop {
        let line_end = bytes
            .windows(2)
            .position(|window| window == b"\r\n")
            .ok_or_else(|| ProviderError::Protocol("truncated chunked body".to_owned()))?;
        let size_text = String::from_utf8_lossy(&bytes[..line_end]);
        let size_text = size_text.split(';').next().unwrap_or_default().trim();
        let size = usize::from_str_radix(size_text, 16)
            .map_err(|_| ProviderError::Protocol(format!("invalid chunk size '{size_text}'")))?;
        bytes = &bytes[line_end + 2..];
        if size == 0 {
            break;
        }
        if bytes.len() < size + 2 {
            return Err(ProviderError::Protocol("truncated chunk data".to_owned()));
        }
        out.extend_from_slice(&bytes[..size]);
        bytes = &bytes[size + 2..];
    }
    String::from_utf8(out).map_err(|_| ProviderError::Protocol("chunked body is not UTF-8".to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    /// Read headers plus the full body (per Content-Length) so the server does not
    /// close the socket with unread data, which would reset the connection on Windows.
    fn read_http_request(stream: &mut TcpStream) -> String {
        let mut data = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            if let Some(pos) = data.windows(4).position(|window| window == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&data[..pos]).to_ascii_lowercase();
                let content_length = head
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if data.len() >= pos + 4 + content_length {
                    break;
                }
            }
            let read = stream.read(&mut chunk).unwrap();
            if read == 0 {
                break;
            }
            data.extend_from_slice(&chunk[..read]);
        }
        String::from_utf8_lossy(&data).into_owned()
    }

    fn request() -> ChatRequest {
        ChatRequest {
            model: "vesper".to_owned(),
            system: Some("be brief".to_owned()),
            prompt: "hi".to_owned(),
            temperature: Some(0.2),
            max_tokens: Some(32),
            messages: Vec::new(),
        }
    }

    #[test]
    fn payload_is_openai_compatible() {
        let payload = chat_payload(&request());
        let value = Json::parse(&payload).unwrap();
        assert_eq!(value.get("model").unwrap().as_str(), Some("vesper"));
        let messages = value.get("messages").unwrap().as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].get("role").unwrap().as_str(), Some("system"));
        assert_eq!(messages[1].get("content").unwrap().as_str(), Some("hi"));
        assert_eq!(value.get("stream").unwrap().as_bool(), Some(false));
    }

    #[test]
    fn post_chat_sends_request_and_parses_reply() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let request_text = read_http_request(&mut stream);
            let body = r#"{"choices":[{"message":{"role":"assistant","content":"pong"}}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
            request_text
        });

        let provider = VesperProvider::new(format!("http://{address}/v1"), Some("secret".to_owned()))
            .with_timeout(Duration::from_secs(5));
        let reply = provider.complete(&request()).unwrap();
        assert_eq!(reply, "pong");

        let sent = server.join().unwrap();
        assert!(sent.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"), "{sent}");
        assert!(sent.contains("Authorization: Bearer secret\r\n"));
        assert!(sent.contains("\"model\":\"vesper\""));
    }

    #[test]
    fn reports_http_errors_and_protocol_problems() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = read_http_request(&mut stream);
            let body = r#"{"error":"boom"}"#;
            let response = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        });
        let provider = VesperProvider::new(format!("http://{address}/v1"), None);
        match provider.complete(&request()) {
            Err(ProviderError::Http { status, .. }) => assert_eq!(status, 500),
            other => panic!("expected HTTP error, got {other:?}"),
        }

        assert!(matches!(
            extract_content(r#"{"choices":[]}"#),
            Err(ProviderError::Protocol(_))
        ));
        assert!(matches!(
            parse_http_url("https://api.openai.com/v1"),
            Err(ProviderError::UnsupportedScheme(_))
        ));
        assert_eq!(
            parse_http_url("http://127.0.0.1:8000/v1/").unwrap(),
            ("127.0.0.1:8000".to_owned(), "/v1/chat/completions".to_owned(), "127.0.0.1:8000".to_owned())
        );
    }

    #[test]
    fn payload_uses_explicit_messages_when_present() {
        let mut req = request();
        req.prompt = "ignored".to_owned();
        req.messages = vec![
            ("system".to_owned(), "be brief".to_owned()),
            ("user".to_owned(), "hello".to_owned()),
            ("assistant".to_owned(), "hi".to_owned()),
            ("user".to_owned(), "again".to_owned()),
        ];
        let payload = chat_payload(&req);
        let value = Json::parse(&payload).unwrap();
        let messages = value.get("messages").unwrap().as_array().unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0].get("role").unwrap().as_str(), Some("system"));
        assert_eq!(messages[1].get("content").unwrap().as_str(), Some("hello"));
        assert_eq!(messages[2].get("role").unwrap().as_str(), Some("assistant"));
        assert_eq!(messages[3].get("content").unwrap().as_str(), Some("again"));
    }

    #[test]
    fn parses_https_urls_according_to_feature() {
        let parsed = parse_url("https://api.example.com/v1");
        #[cfg(feature = "tls")]
        {
            let (address, path, host, tls) = parsed.unwrap();
            assert_eq!(address, "api.example.com:443");
            assert_eq!(path, "/v1/chat/completions");
            assert_eq!(host, "api.example.com");
            assert!(tls);
        }
        #[cfg(not(feature = "tls"))]
        assert!(matches!(parsed, Err(ProviderError::UnsupportedScheme(_))));
    }

    #[test]
    fn decodes_chunked_responses() {
        let text = decode_chunked(b"4\r\npong\r\n0\r\n\r\n").unwrap();
        assert_eq!(text, "pong");
    }
}
