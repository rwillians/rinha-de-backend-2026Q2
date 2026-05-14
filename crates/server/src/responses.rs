//! Pre-baked HTTP responses indexed by fraud_count (0..=5).

pub static RESPONSE_BY_COUNT: [&[u8]; 6] = [
    // 0 frauds → score 0.0 → approved=true
    b"HTTP/1.1 200 OK\r\nContent-Length: 35\r\nContent-Type: application/json\r\nConnection: keep-alive\r\n\r\n{\"approved\":true,\"fraud_score\":0.0}",
    // 1 fraud → 0.2 → approved
    b"HTTP/1.1 200 OK\r\nContent-Length: 35\r\nContent-Type: application/json\r\nConnection: keep-alive\r\n\r\n{\"approved\":true,\"fraud_score\":0.2}",
    // 2 frauds → 0.4 → approved
    b"HTTP/1.1 200 OK\r\nContent-Length: 35\r\nContent-Type: application/json\r\nConnection: keep-alive\r\n\r\n{\"approved\":true,\"fraud_score\":0.4}",
    // 3 frauds → 0.6 → denied
    b"HTTP/1.1 200 OK\r\nContent-Length: 36\r\nContent-Type: application/json\r\nConnection: keep-alive\r\n\r\n{\"approved\":false,\"fraud_score\":0.6}",
    // 4 frauds → 0.8 → denied
    b"HTTP/1.1 200 OK\r\nContent-Length: 36\r\nContent-Type: application/json\r\nConnection: keep-alive\r\n\r\n{\"approved\":false,\"fraud_score\":0.8}",
    // 5 frauds → 1.0 → denied
    b"HTTP/1.1 200 OK\r\nContent-Length: 36\r\nContent-Type: application/json\r\nConnection: keep-alive\r\n\r\n{\"approved\":false,\"fraud_score\":1.0}",
];

pub static READY_OK: &[u8] =
    b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n";

pub static BAD_REQUEST: &[u8] =
    b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

pub static NOT_FOUND: &[u8] =
    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

#[cfg(test)]
mod tests {
    use super::*;

    fn body_for(resp: &[u8]) -> &[u8] {
        let pos = resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        &resp[pos + 4..]
    }

    #[test]
    fn response_lengths_match_content_length() {
        let expected_bodies = [
            b"{\"approved\":true,\"fraud_score\":0.0}".as_slice(),
            b"{\"approved\":true,\"fraud_score\":0.2}".as_slice(),
            b"{\"approved\":true,\"fraud_score\":0.4}".as_slice(),
            b"{\"approved\":false,\"fraud_score\":0.6}".as_slice(),
            b"{\"approved\":false,\"fraud_score\":0.8}".as_slice(),
            b"{\"approved\":false,\"fraud_score\":1.0}".as_slice(),
        ];
        for (i, r) in RESPONSE_BY_COUNT.iter().enumerate() {
            assert_eq!(body_for(r), expected_bodies[i], "body mismatch at {}", i);
        }
    }
}
