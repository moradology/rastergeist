//! Compact, bounded, zero-dependency JSON parser for Zarr v3 `zarr.json` documents.
use crate::FormatError;
use std::{collections::BTreeMap, ops::Index};

const MAX_DEPTH: usize = 64;
static NULL: Value = Value::Null;

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Value {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Value>),
    Object(BTreeMap<String, Value>),
}

impl Value {
    pub(super) fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    pub(super) fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub(super) fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub(super) fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(n)
                if *n >= 0.0 && n.is_finite() && n.fract() == 0.0 && *n < ((1u64 << 53) as f64) =>
            {
                Some(*n as u64)
            }
            _ => None,
        }
    }

    pub(super) fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }
}

impl Index<&str> for Value {
    type Output = Value;

    fn index(&self, key: &str) -> &Self::Output {
        self.get(key).unwrap_or(&NULL)
    }
}

impl PartialEq<&str> for Value {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == Some(*other)
    }
}

pub(super) fn parse(input: &[u8]) -> Result<Value, FormatError> {
    let text = std::str::from_utf8(input).map_err(|_| FormatError::Zarr("invalid zarr.json"))?;
    let mut parser = Parser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(FormatError::Zarr("invalid zarr.json"));
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value, FormatError> {
        if depth > MAX_DEPTH {
            return Err(FormatError::Zarr("zarr.json exceeds nesting limit"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(Value::String),
            Some(b't') => self.parse_literal(b"true", Value::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", Value::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", Value::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => Err(FormatError::Zarr("invalid zarr.json")),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: Value) -> Result<Value, FormatError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(FormatError::Zarr("invalid zarr.json"))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Value, FormatError> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(FormatError::Zarr("invalid zarr.json"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(FormatError::Zarr("invalid zarr.json"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Object(map));
                }
                _ => return Err(FormatError::Zarr("invalid zarr.json")),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value, FormatError> {
        self.pos += 1;
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Array(arr));
        }
        loop {
            arr.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Value::Array(arr));
                }
                _ => return Err(FormatError::Zarr("invalid zarr.json")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, FormatError> {
        self.pos += 1;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or(FormatError::Zarr("invalid zarr.json"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self.read_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&hex) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(FormatError::Zarr("invalid zarr.json"));
                                }
                                self.pos += 2;
                                let low = self.read_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(FormatError::Zarr("invalid zarr.json"));
                                }
                                let code = 0x10000
                                    + (((hex as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                char::from_u32(code)
                                    .ok_or(FormatError::Zarr("invalid zarr.json"))?
                            } else {
                                char::from_u32(hex as u32)
                                    .ok_or(FormatError::Zarr("invalid zarr.json"))?
                            };
                            out.push(ch);
                        }
                        _ => return Err(FormatError::Zarr("invalid zarr.json")),
                    }
                }
                0x00..=0x1F => return Err(FormatError::Zarr("invalid zarr.json")),
                _ => {
                    let start = self.pos - 1;
                    while let Some(&next) = self.bytes.get(self.pos) {
                        if next == b'"' || next == b'\\' || next < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| FormatError::Zarr("invalid zarr.json"))?;
                    out.push_str(slice);
                }
            }
        }
        Err(FormatError::Zarr("invalid zarr.json"))
    }

    fn read_hex4(&mut self) -> Result<u16, FormatError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or(FormatError::Zarr("invalid zarr.json"))?;
        self.pos += 4;
        let s = std::str::from_utf8(slice).map_err(|_| FormatError::Zarr("invalid zarr.json"))?;
        u16::from_str_radix(s, 16).map_err(|_| FormatError::Zarr("invalid zarr.json"))
    }

    fn parse_number(&mut self) -> Result<Value, FormatError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(FormatError::Zarr("invalid zarr.json")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(FormatError::Zarr("invalid zarr.json"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(FormatError::Zarr("invalid zarr.json"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| FormatError::Zarr("invalid zarr.json"))?;
        let n: f64 = s
            .parse()
            .map_err(|_| FormatError::Zarr("invalid zarr.json"))?;
        if !n.is_finite() {
            return Err(FormatError::Zarr("invalid zarr.json"));
        }
        Ok(Value::Number(n))
    }
}
