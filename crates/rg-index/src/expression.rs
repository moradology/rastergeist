//! Small native expression frontend for the same arithmetic used by STAC
//! query programs. b0, b1, ... are positional VM inputs. Physical TIFF bands
//! in --bind are one-based; a bare asset name binds in declaration order.
use rg_expr::{Dag, NodeId, Op, Program};
use rg_index::Error;
use std::collections::BTreeMap;
type Result<T> = std::result::Result<T, Error>;

pub fn bindings(spec: &str) -> Result<(Vec<u16>, BTreeMap<String, u8>)> {
    let mut bands = Vec::new();
    let mut names = BTreeMap::new();
    for token in spec.split(',').map(str::trim) {
        let slot = u8::try_from(bands.len())?;
        let (name, band) = if let Some((name, n)) = token.split_once('=') {
            (name, n.parse::<u16>()?)
        } else if let Ok(n) = token.parse() {
            ("", n)
        } else {
            (token, u16::from(slot) + 1)
        };
        bands.push(band.checked_sub(1).ok_or("TIFF band numbers start at 1")?);
        if !name.is_empty() && names.insert(name.to_owned(), slot).is_some() {
            return Err("duplicate binding alias".into());
        }
        if token.is_empty() {
            return Err("empty binding".into());
        }
    }
    Ok((bands, names))
}
pub fn compile(src: &str, aliases: &BTreeMap<String, u8>) -> Result<Program> {
    let expr = src.split_once('=').map_or(src, |(_, expr)| expr);
    let mut parser = Parser {
        rest: expr.trim(),
        dag: Dag::new(),
        aliases,
    };
    if expr.len() > 4096 {
        return Err("expression too long".into());
    }
    let root = parser.expr(0, 0)?;
    if !parser.rest.is_empty() {
        return Err("unexpected trailing expression".into());
    }
    Ok(parser.dag.compile(root)?)
}
struct Parser<'a> {
    rest: &'a str,
    dag: Dag,
    aliases: &'a BTreeMap<String, u8>,
}
impl Parser<'_> {
    fn eat(&mut self, s: &str) -> bool {
        if let Some(rest) = self.rest.strip_prefix(s) {
            self.rest = rest.trim_start();
            true
        } else {
            false
        }
    }
    fn need(&mut self, s: &str) -> Result<()> {
        if self.eat(s) {
            Ok(())
        } else {
            Err(format!("expected {s}").into())
        }
    }
    fn expr(&mut self, min: u8, depth: u16) -> Result<NodeId> {
        if depth > 64 {
            return Err("expression nesting limit".into());
        }
        let mut left = self.atom(depth + 1)?;
        while let Some(op) = self.rest.as_bytes().first().copied() {
            let p = match op {
                b'<' | b'>' => 1,
                b'+' | b'-' => 2,
                b'*' | b'/' => 3,
                _ => break,
            };
            if p < min {
                break;
            }
            self.rest = self.rest[1..].trim_start();
            let rhs = self.expr(p + 1, depth + 1)?;
            left = match op {
                b'<' => self.dag.cmp_lt(left, rhs),
                b'>' => self.dag.cmp_gt(left, rhs),
                b'+' => self.dag.add(left, rhs),
                b'-' => self.dag.sub(left, rhs),
                b'*' => self.dag.mul(left, rhs),
                _ => self.dag.div(left, rhs),
            };
        }
        Ok(left)
    }
    fn atom(&mut self, depth: u16) -> Result<NodeId> {
        if self.eat("(") {
            let e = self.expr(0, depth)?;
            self.need(")")?;
            return Ok(e);
        }
        if self.eat("-") {
            let e = self.expr(4, depth)?;
            if let Op::Const(c) = self.dag.nodes()[e.0 as usize] {
                return Ok(self.dag.constant(-c.get()));
            }
            let minus = self.dag.constant(-1.);
            return Ok(self.dag.mul(minus, e));
        }
        let head = *self.rest.as_bytes().first().ok_or("expected expression")?;
        if head.is_ascii_digit() || head == b'.' {
            let bytes = self.rest.as_bytes();
            let mut n = 0;
            while n < bytes.len() && (bytes[n].is_ascii_digit() || bytes[n] == b'.') {
                n += 1;
            }
            if bytes.get(n).is_some_and(|b| matches!(b, b'e' | b'E')) {
                n += 1;
                if bytes.get(n).is_some_and(|b| matches!(b, b'+' | b'-')) {
                    n += 1;
                }
                while bytes.get(n).is_some_and(u8::is_ascii_digit) {
                    n += 1;
                }
            }
            let v = self.rest[..n].parse()?;
            self.rest = self.rest[n..].trim_start();
            return Ok(self.dag.constant(v));
        }
        let n = self
            .rest
            .bytes()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == b'_')
            .count();
        if n == 0 {
            return Err("invalid expression token".into());
        }
        let name = &self.rest[..n];
        self.rest = self.rest[n..].trim_start();
        if !self.eat("(") {
            let i = name
                .strip_prefix('b')
                .and_then(|s| s.parse::<u8>().ok())
                .or_else(|| self.aliases.get(name).copied())
                .ok_or("unknown input name")?;
            return Ok(self.dag.band(i));
        }
        let mut args = Vec::new();
        loop {
            args.push(self.expr(0, depth)?);
            if !self.eat(",") {
                break;
            }
        }
        self.need(")")?;
        Ok(match (name, args.as_slice()) {
            ("abs", [x]) => self.dag.abs(*x),
            ("sqrt", [x]) => self.dag.sqrt(*x),
            ("log10", [x]) => self.dag.log10(*x),
            ("isvalid", [x]) => self.dag.is_valid(*x),
            ("coalesce", [a, b]) => self.dag.coalesce(*a, *b),
            ("where", [c, t, e]) => self.dag.select(*c, *t, *e),
            ("clamp", [x, lo, hi]) => {
                let (Op::Const(l), Op::Const(h)) = (
                    self.dag.nodes()[lo.0 as usize],
                    self.dag.nodes()[hi.0 as usize],
                ) else {
                    return Err("clamp bounds must be constants".into());
                };
                self.dag.clamp(*x, l.get(), h.get())
            }
            _ => return Err("unknown expression function or arity".into()),
        })
    }
}
