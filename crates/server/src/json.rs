//! Tight, schema-aware JSON extractor for the `/fraud-score` payload.
//!
//! We don't build a generic DOM; we walk the body once, looking for the
//! specific keys we care about at known nesting depths. The payload is well-
//! formed and produced by `JSON.stringify`, so we trust ASCII + no escapes
//! inside string values we extract.
//!
//! Allocation policy: zero. All string fields come back as slices into the
//! input buffer. The known_merchants list is exposed as a raw slice; the
//! caller can scan it for the merchant id.

#[derive(Debug, Default)]
pub struct Fields<'a> {
    pub amount: f32,
    pub installments: u32,
    pub requested_at: &'a [u8],

    pub customer_avg_amount: f32,
    pub tx_count_24h: u32,
    pub known_merchants_raw: &'a [u8], // raw JSON between `[` and `]`

    pub merchant_id: &'a [u8],
    pub merchant_mcc: &'a [u8],
    pub merchant_avg_amount: f32,

    pub is_online: bool,
    pub card_present: bool,
    pub km_from_home: f32,

    pub last_transaction: Option<LastTx<'a>>,
}

#[derive(Debug)]
pub struct LastTx<'a> {
    pub timestamp: &'a [u8],
    pub km_from_current: f32,
}

#[derive(Debug, PartialEq)]
pub enum JsonError {
    UnexpectedEof,
    Malformed,
}

type Result<T> = core::result::Result<T, JsonError>;

pub fn extract<'a>(buf: &'a [u8]) -> Result<Fields<'a>> {
    let mut p = Parser::new(buf);
    let mut out = Fields::default();

    p.expect(b'{')?;
    loop {
        if p.peek()? == b'}' {
            p.bump();
            break;
        }
        if p.peek()? == b',' {
            p.bump();
        }
        let key = p.string()?;
        p.expect(b':')?;
        match key {
            b"transaction" => parse_transaction(&mut p, &mut out)?,
            b"customer" => parse_customer(&mut p, &mut out)?,
            b"merchant" => parse_merchant(&mut p, &mut out)?,
            b"terminal" => parse_terminal(&mut p, &mut out)?,
            b"last_transaction" => parse_last_tx(&mut p, &mut out)?,
            _ => p.skip_value()?,
        }
    }
    Ok(out)
}

fn parse_transaction<'a>(p: &mut Parser<'a>, out: &mut Fields<'a>) -> Result<()> {
    p.expect(b'{')?;
    loop {
        if p.peek()? == b'}' {
            p.bump();
            break;
        }
        if p.peek()? == b',' {
            p.bump();
        }
        let key = p.string()?;
        p.expect(b':')?;
        match key {
            b"amount" => out.amount = p.f32()?,
            b"installments" => out.installments = p.u32()?,
            b"requested_at" => out.requested_at = p.string()?,
            _ => p.skip_value()?,
        }
    }
    Ok(())
}

fn parse_customer<'a>(p: &mut Parser<'a>, out: &mut Fields<'a>) -> Result<()> {
    p.expect(b'{')?;
    loop {
        if p.peek()? == b'}' {
            p.bump();
            break;
        }
        if p.peek()? == b',' {
            p.bump();
        }
        let key = p.string()?;
        p.expect(b':')?;
        match key {
            b"avg_amount" => out.customer_avg_amount = p.f32()?,
            b"tx_count_24h" => out.tx_count_24h = p.u32()?,
            b"known_merchants" => out.known_merchants_raw = p.raw_array()?,
            _ => p.skip_value()?,
        }
    }
    Ok(())
}

fn parse_merchant<'a>(p: &mut Parser<'a>, out: &mut Fields<'a>) -> Result<()> {
    p.expect(b'{')?;
    loop {
        if p.peek()? == b'}' {
            p.bump();
            break;
        }
        if p.peek()? == b',' {
            p.bump();
        }
        let key = p.string()?;
        p.expect(b':')?;
        match key {
            b"id" => out.merchant_id = p.string()?,
            b"mcc" => out.merchant_mcc = p.string()?,
            b"avg_amount" => out.merchant_avg_amount = p.f32()?,
            _ => p.skip_value()?,
        }
    }
    Ok(())
}

fn parse_terminal<'a>(p: &mut Parser<'a>, out: &mut Fields<'a>) -> Result<()> {
    p.expect(b'{')?;
    loop {
        if p.peek()? == b'}' {
            p.bump();
            break;
        }
        if p.peek()? == b',' {
            p.bump();
        }
        let key = p.string()?;
        p.expect(b':')?;
        match key {
            b"is_online" => out.is_online = p.bool_val()?,
            b"card_present" => out.card_present = p.bool_val()?,
            b"km_from_home" => out.km_from_home = p.f32()?,
            _ => p.skip_value()?,
        }
    }
    Ok(())
}

fn parse_last_tx<'a>(p: &mut Parser<'a>, out: &mut Fields<'a>) -> Result<()> {
    if p.peek()? == b'n' {
        // null
        let s = p.raw_token()?;
        if s != b"null" {
            return Err(JsonError::Malformed);
        }
        out.last_transaction = None;
        return Ok(());
    }
    p.expect(b'{')?;
    let mut ts: &[u8] = b"";
    let mut km: f32 = 0.0;
    loop {
        if p.peek()? == b'}' {
            p.bump();
            break;
        }
        if p.peek()? == b',' {
            p.bump();
        }
        let key = p.string()?;
        p.expect(b':')?;
        match key {
            b"timestamp" => ts = p.string()?,
            b"km_from_current" => km = p.f32()?,
            _ => p.skip_value()?,
        }
    }
    out.last_transaction = Some(LastTx {
        timestamp: ts,
        km_from_current: km,
    });
    Ok(())
}

struct Parser<'a> {
    buf: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, i: 0 }
    }

    #[inline]
    fn peek(&mut self) -> Result<u8> {
        self.skip_ws();
        if self.i >= self.buf.len() {
            Err(JsonError::UnexpectedEof)
        } else {
            Ok(self.buf[self.i])
        }
    }

    #[inline]
    fn bump(&mut self) {
        self.i += 1;
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.i < self.buf.len() {
            match self.buf[self.i] {
                b' ' | b'\t' | b'\n' | b'\r' => self.i += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn expect(&mut self, b: u8) -> Result<()> {
        self.skip_ws();
        if self.i < self.buf.len() && self.buf[self.i] == b {
            self.i += 1;
            Ok(())
        } else {
            Err(JsonError::Malformed)
        }
    }

    /// Reads a JSON string and returns its inner bytes (assumes no escapes).
    fn string(&mut self) -> Result<&'a [u8]> {
        self.expect(b'"')?;
        let start = self.i;
        while self.i < self.buf.len() && self.buf[self.i] != b'"' {
            self.i += 1;
        }
        if self.i >= self.buf.len() {
            return Err(JsonError::UnexpectedEof);
        }
        let end = self.i;
        self.i += 1; // closing "
        Ok(&self.buf[start..end])
    }

    /// Reads a JSON number as f32.
    fn f32(&mut self) -> Result<f32> {
        self.skip_ws();
        let start = self.i;
        while self.i < self.buf.len() {
            match self.buf[self.i] {
                b'0'..=b'9' | b'.' | b'-' | b'+' | b'e' | b'E' => self.i += 1,
                _ => break,
            }
        }
        let s = &self.buf[start..self.i];
        // SAFETY: numeric ASCII subset, valid UTF-8.
        let s = unsafe { core::str::from_utf8_unchecked(s) };
        s.parse::<f32>().map_err(|_| JsonError::Malformed)
    }

    /// Reads a JSON integer as u32.
    fn u32(&mut self) -> Result<u32> {
        self.skip_ws();
        let mut n: u32 = 0;
        let mut any = false;
        while self.i < self.buf.len() {
            let b = self.buf[self.i];
            if b.is_ascii_digit() {
                n = n
                    .checked_mul(10)
                    .and_then(|x| x.checked_add((b - b'0') as u32))
                    .ok_or(JsonError::Malformed)?;
                self.i += 1;
                any = true;
            } else {
                break;
            }
        }
        if !any {
            return Err(JsonError::Malformed);
        }
        Ok(n)
    }

    fn bool_val(&mut self) -> Result<bool> {
        self.skip_ws();
        let t = self.raw_token()?;
        match t {
            b"true" => Ok(true),
            b"false" => Ok(false),
            _ => Err(JsonError::Malformed),
        }
    }

    /// Returns the raw byte slice inside a JSON array `[ ... ]` (without
    /// surrounding brackets).
    fn raw_array(&mut self) -> Result<&'a [u8]> {
        self.expect(b'[')?;
        let start = self.i;
        let mut depth = 1usize;
        let mut in_str = false;
        while self.i < self.buf.len() {
            let b = self.buf[self.i];
            if in_str {
                if b == b'\\' {
                    self.i += 2;
                    continue;
                }
                if b == b'"' {
                    in_str = false;
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'[' | b'{' => depth += 1,
                    b']' => {
                        depth -= 1;
                        if depth == 0 {
                            let end = self.i;
                            self.i += 1;
                            return Ok(&self.buf[start..end]);
                        }
                    }
                    b'}' => depth -= 1,
                    _ => {}
                }
            }
            self.i += 1;
        }
        Err(JsonError::UnexpectedEof)
    }

    fn raw_token(&mut self) -> Result<&'a [u8]> {
        self.skip_ws();
        let start = self.i;
        while self.i < self.buf.len() && self.buf[self.i].is_ascii_alphabetic() {
            self.i += 1;
        }
        Ok(&self.buf[start..self.i])
    }

    fn skip_value(&mut self) -> Result<()> {
        self.skip_ws();
        if self.i >= self.buf.len() {
            return Err(JsonError::UnexpectedEof);
        }
        match self.buf[self.i] {
            b'"' => {
                let _ = self.string()?;
            }
            b'{' => {
                self.skip_block(b'{', b'}')?;
            }
            b'[' => {
                self.skip_block(b'[', b']')?;
            }
            _ => {
                while self.i < self.buf.len() {
                    let b = self.buf[self.i];
                    if matches!(b, b',' | b'}' | b']') {
                        break;
                    }
                    self.i += 1;
                }
            }
        }
        Ok(())
    }

    fn skip_block(&mut self, open: u8, close: u8) -> Result<()> {
        self.i += 1; // open
        let mut depth = 1usize;
        let mut in_str = false;
        while self.i < self.buf.len() && depth > 0 {
            let b = self.buf[self.i];
            if in_str {
                if b == b'\\' {
                    self.i += 2;
                    continue;
                }
                if b == b'"' {
                    in_str = false;
                }
            } else {
                if b == b'"' {
                    in_str = true;
                } else if b == open {
                    depth += 1;
                } else if b == close {
                    depth -= 1;
                }
            }
            self.i += 1;
        }
        if depth != 0 {
            Err(JsonError::UnexpectedEof)
        } else {
            Ok(())
        }
    }
}

/// True if `needle` (a quoted-string id like `"MERC-016"`) is present in the
/// raw known_merchants slice (which is `"a","b","c"` form, no brackets).
pub fn known_merchants_contains(raw: &[u8], merchant_id: &[u8]) -> bool {
    if merchant_id.is_empty() {
        return false;
    }
    // Walk strings inside raw; raw looks like `"MERC-...","MERC-..."` etc.
    let mut i = 0usize;
    while i < raw.len() {
        if raw[i] == b'"' {
            let start = i + 1;
            let mut j = start;
            while j < raw.len() && raw[j] != b'"' {
                j += 1;
            }
            if j > raw.len() {
                return false;
            }
            if &raw[start..j] == merchant_id {
                return true;
            }
            i = j + 1;
        } else {
            i += 1;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &[u8] = br#"{"transaction":{"amount":41.12,"installments":2,"requested_at":"2026-03-11T18:45:53Z"},"customer":{"avg_amount":82.24,"tx_count_24h":3,"known_merchants":["MERC-003","MERC-016"]},"merchant":{"id":"MERC-016","mcc":"5411","avg_amount":60.25},"terminal":{"is_online":false,"card_present":true,"km_from_home":29.2331036248},"last_transaction":null}"#;

    #[test]
    fn parses_no_last_tx() {
        let f = extract(SAMPLE).unwrap();
        assert!((f.amount - 41.12).abs() < 1e-3);
        assert_eq!(f.installments, 2);
        assert_eq!(f.requested_at, b"2026-03-11T18:45:53Z");
        assert!((f.customer_avg_amount - 82.24).abs() < 1e-3);
        assert_eq!(f.tx_count_24h, 3);
        assert!(known_merchants_contains(f.known_merchants_raw, b"MERC-016"));
        assert!(!known_merchants_contains(f.known_merchants_raw, b"MERC-099"));
        assert_eq!(f.merchant_id, b"MERC-016");
        assert_eq!(f.merchant_mcc, b"5411");
        assert!((f.merchant_avg_amount - 60.25).abs() < 1e-3);
        assert!(!f.is_online);
        assert!(f.card_present);
        assert!((f.km_from_home - 29.2331).abs() < 1e-2);
        assert!(f.last_transaction.is_none());
    }

    const SAMPLE_WITH_LAST: &[u8] = br#"{"transaction":{"amount":384.88,"installments":3,"requested_at":"2026-03-11T20:23:35Z"},"customer":{"avg_amount":769.76,"tx_count_24h":3,"known_merchants":["MERC-001"]},"merchant":{"id":"MERC-001","mcc":"5912","avg_amount":298.95},"terminal":{"is_online":false,"card_present":true,"km_from_home":13.7090520965},"last_transaction":{"timestamp":"2026-03-11T14:58:35Z","km_from_current":18.8626479774}}"#;

    #[test]
    fn parses_with_last_tx() {
        let f = extract(SAMPLE_WITH_LAST).unwrap();
        let lt = f.last_transaction.expect("expected last_transaction");
        assert_eq!(lt.timestamp, b"2026-03-11T14:58:35Z");
        assert!((lt.km_from_current - 18.8626).abs() < 1e-2);
    }
}
