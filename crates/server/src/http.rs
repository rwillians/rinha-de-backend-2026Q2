//! Minimal HTTP/1.1 head parser. We only handle the two requests the bench sends.

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Method {
    Get,
    Post,
    Unknown,
}

#[derive(Debug)]
pub struct ReqHead<'a> {
    pub method: Method,
    pub path: &'a [u8],
    pub content_length: usize,
    pub keep_alive: bool,
    /// Index in `buf` where the body starts (after the \r\n\r\n).
    pub head_len: usize,
}

#[derive(Debug, PartialEq)]
pub enum ParseStatus {
    Incomplete,
    Bad,
}

pub fn parse<'a>(buf: &'a [u8]) -> Result<ReqHead<'a>, ParseStatus> {
    let head_end = match find_head_end(buf) {
        Some(i) => i,
        None => return Err(ParseStatus::Incomplete),
    };
    let head = &buf[..head_end];

    // First line: "<METHOD> <PATH> HTTP/1.1"
    let first_eol = match memchr(head, b'\r') {
        Some(i) => i,
        None => return Err(ParseStatus::Bad),
    };
    let first_line = &head[..first_eol];

    let (method, path_start) = if first_line.starts_with(b"GET ") {
        (Method::Get, 4)
    } else if first_line.starts_with(b"POST ") {
        (Method::Post, 5)
    } else {
        (Method::Unknown, 0)
    };

    if method == Method::Unknown {
        return Err(ParseStatus::Bad);
    }

    let rest = &first_line[path_start..];
    let path_end = match memchr(rest, b' ') {
        Some(i) => i,
        None => return Err(ParseStatus::Bad),
    };
    let path = &rest[..path_end];

    // Headers
    let mut content_length: usize = 0;
    let mut keep_alive = true; // HTTP/1.1 default
    let mut cursor = first_eol + 2; // skip \r\n
    while cursor < head.len() {
        // find end of this line
        let line_eol = match memchr_from(head, b'\r', cursor) {
            Some(i) => i,
            None => break,
        };
        let line = &head[cursor..line_eol];
        if line.is_empty() {
            break;
        }
        // Find ':'
        if let Some(colon) = memchr(line, b':') {
            let name = &line[..colon];
            let mut val_start = colon + 1;
            while val_start < line.len() && (line[val_start] == b' ' || line[val_start] == b'\t')
            {
                val_start += 1;
            }
            let value = &line[val_start..];
            if eq_ignore_ascii_case(name, b"content-length") {
                content_length = parse_usize(value).unwrap_or(0);
            } else if eq_ignore_ascii_case(name, b"connection") {
                if eq_ignore_ascii_case(value, b"close") {
                    keep_alive = false;
                }
            }
        }
        cursor = line_eol + 2;
    }

    Ok(ReqHead {
        method,
        path,
        content_length,
        keep_alive,
        head_len: head_end,
    })
}

#[inline]
fn find_head_end(buf: &[u8]) -> Option<usize> {
    if buf.len() < 4 {
        return None;
    }
    let pat = b"\r\n\r\n";
    let mut i = 0;
    while i + 4 <= buf.len() {
        if buf[i] == b'\r' && &buf[i..i + 4] == pat {
            return Some(i + 4);
        }
        i += 1;
    }
    None
}

#[inline]
fn memchr(buf: &[u8], needle: u8) -> Option<usize> {
    buf.iter().position(|&b| b == needle)
}

#[inline]
fn memchr_from(buf: &[u8], needle: u8, from: usize) -> Option<usize> {
    buf[from..].iter().position(|&b| b == needle).map(|i| i + from)
}

#[inline]
fn eq_ignore_ascii_case(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for i in 0..a.len() {
        if a[i].eq_ignore_ascii_case(&b[i]) == false {
            return false;
        }
    }
    true
}

#[inline]
fn parse_usize(buf: &[u8]) -> Option<usize> {
    let mut n: usize = 0;
    let mut any = false;
    for &b in buf {
        match b {
            b'0'..=b'9' => {
                n = n.checked_mul(10)?.checked_add((b - b'0') as usize)?;
                any = true;
            }
            b' ' | b'\t' => {
                if any {
                    break;
                }
            }
            _ => return None,
        }
    }
    if any {
        Some(n)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_post_with_body() {
        let req = b"POST /fraud-score HTTP/1.1\r\nHost: localhost\r\nContent-Length: 7\r\nContent-Type: application/json\r\n\r\n{\"x\":1}";
        let head = parse(req).unwrap();
        assert_eq!(head.method, Method::Post);
        assert_eq!(head.path, b"/fraud-score");
        assert_eq!(head.content_length, 7);
        assert!(head.keep_alive);
        assert_eq!(&req[head.head_len..head.head_len + head.content_length], b"{\"x\":1}");
    }

    #[test]
    fn parses_get_ready() {
        let req = b"GET /ready HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let head = parse(req).unwrap();
        assert_eq!(head.method, Method::Get);
        assert_eq!(head.path, b"/ready");
        assert_eq!(head.content_length, 0);
    }

    #[test]
    fn incomplete_until_double_crlf() {
        let req = b"POST /x HTTP/1.1\r\nHost: localhost\r\n";
        assert_eq!(parse(req).unwrap_err(), ParseStatus::Incomplete);
    }

    #[test]
    fn connection_close_disables_keepalive() {
        let req = b"GET /ready HTTP/1.1\r\nConnection: close\r\n\r\n";
        let head = parse(req).unwrap();
        assert!(!head.keep_alive);
    }
}
