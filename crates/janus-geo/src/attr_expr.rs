//! A vector layer's select by expression: a small SQL WHERE over a feature's attributes (the fields' texts, "" is
//! NULL) and its FID, parsed once against the layer's fields and evaluated feature by feature.
//!
//! Names: a field bare (letters, digits and `_`; matched exactly, else ignoring the case) or in "double quotes"
//! (spaces, or a name that is a keyword); `$fid`, or `fid` when no field has that name, is the feature id.
//! Literals: numbers (`12`, `3.5`, `1e-3`), 'strings' (`''` is a quote), NULL, TRUE, FALSE.
//! Operators, from the loosest: OR, AND, NOT, the comparisons (`=` `==` `!=` `<>` `<` `<=` `>` `>=`, `IS [NOT] NULL`,
//! `[NOT] IN (a, b, ...)`, `[NOT] BETWEEN a AND b`, `[NOT] LIKE`, `[NOT] ILIKE`), `+ -`, `* /`, unary `-`.
//! Keywords are case-insensitive. LIKE is case-sensitive and ILIKE is not; `%` is any run of characters (even none)
//! and `_` is one character.
//!
//! Values: an empty field is NULL. A comparison with NULL is NULL, as NOT and a NULL operand of AND and OR follow
//! SQL's three values (OR true gives true, AND false gives false); a NULL result selects nothing, so test for
//! NULL with IS NULL. A field is compared with a number as a number when its text is one (else the comparison is
//! false), with a string as text (case-sensitive, byte order), with another field as numbers when both are
//! numbers (else as text). Arithmetic on what is not a number, and a division by zero, give NULL. A NULL in an IN
//! list matches nothing.

use std::cmp::Ordering;

/// Why an expression was refused, and where (a character's index, from 0).
#[derive(Clone, Debug, PartialEq)]
pub struct ParseError {
    pub message: String,
    pub position: usize,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (at character {})", self.message, self.position + 1)
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Str(String),
    /// a bare word (a field, a keyword or `$fid`)
    Word(String),
    /// a "quoted" name
    Quoted(String),
    Op(&'static str),
    Open,
    Close,
    Comma,
}

fn lex(src: &str) -> Result<Vec<(Tok, usize)>, ParseError> {
    let cs: Vec<char> = src.chars().collect();
    let err = |message: String, position: usize| ParseError { message, position };
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        let at = i;
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || (c == '.' && cs.get(i + 1).is_some_and(char::is_ascii_digit)) {
            while i < cs.len() && cs[i].is_ascii_digit() {
                i += 1;
            }
            if cs.get(i) == Some(&'.') {
                i += 1;
                while i < cs.len() && cs[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if matches!(cs.get(i), Some('e' | 'E')) {
                let mut j = i + 1;
                if matches!(cs.get(j), Some('+' | '-')) {
                    j += 1;
                }
                if cs.get(j).is_some_and(char::is_ascii_digit) {
                    while j < cs.len() && cs[j].is_ascii_digit() {
                        j += 1;
                    }
                    i = j;
                }
            }
            let text: String = cs[at..i].iter().collect();
            if cs.get(i).is_some_and(|&c| word(c)) {
                return Err(err(
                    format!("'{}' is not a number: put a name in \"double quotes\"", {
                        let mut j = i;
                        while j < cs.len() && word(cs[j]) {
                            j += 1;
                        }
                        cs[at..j].iter().collect::<String>()
                    }),
                    at,
                ));
            }
            let n: f64 = text.parse().map_err(|_| err(format!("'{text}' is not a number"), at))?;
            out.push((Tok::Num(n), at));
        } else if c == '\'' || c == '"' {
            let mut s = String::new();
            i += 1;
            loop {
                match cs.get(i) {
                    None => {
                        let what = if c == '\'' { "string, closed by '" } else { "name, closed by \"" };
                        return Err(err(format!("the {what} is missing"), at));
                    }
                    Some(&q) if q == c => {
                        if cs.get(i + 1) == Some(&c) {
                            s.push(c); // doubled: the quote itself
                            i += 2;
                        } else {
                            i += 1;
                            break;
                        }
                    }
                    Some(&x) => {
                        s.push(x);
                        i += 1;
                    }
                }
            }
            out.push((if c == '\'' { Tok::Str(s) } else { Tok::Quoted(s) }, at));
        } else if word(c) || c == '$' {
            i += 1;
            while i < cs.len() && word(cs[i]) {
                i += 1;
            }
            out.push((Tok::Word(cs[at..i].iter().collect()), at));
        } else {
            let two: String = cs[i..(i + 2).min(cs.len())].iter().collect();
            let tok = match two.as_str() {
                "==" => Some(("=", 2)),
                "!=" => Some(("!=", 2)),
                "<>" => Some(("!=", 2)),
                "<=" => Some(("<=", 2)),
                ">=" => Some((">=", 2)),
                _ => None,
            };
            if let Some((op, n)) = tok {
                out.push((Tok::Op(op), at));
                i += n;
                continue;
            }
            let t = match c {
                '=' => Tok::Op("="),
                '<' => Tok::Op("<"),
                '>' => Tok::Op(">"),
                '+' => Tok::Op("+"),
                '-' => Tok::Op("-"),
                '*' => Tok::Op("*"),
                '/' => Tok::Op("/"),
                '(' => Tok::Open,
                ')' => Tok::Close,
                ',' => Tok::Comma,
                '!' => return Err(err("'!' alone means nothing: use != or NOT".into(), at)),
                _ => return Err(err(format!("unexpected '{c}'"), at)),
            };
            out.push((t, at));
            i += 1;
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Arith {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Debug, PartialEq)]
enum Node {
    Num(f64),
    Str(String),
    Null,
    Bool(bool),
    Field(usize),
    Fid,
    Neg(Box<Node>),
    Arith(Arith, Box<Node>, Box<Node>),
    Cmp(Cmp, Box<Node>, Box<Node>),
    And(Box<Node>, Box<Node>),
    Or(Box<Node>, Box<Node>),
    Not(Box<Node>),
    IsNull(Box<Node>, bool),
    In(Box<Node>, Vec<Node>, bool),
    Between(Box<Node>, Box<Node>, Box<Node>, bool),
    /// the value, the pattern, whether the case is ignored, whether it is negated
    Like(Box<Node>, Box<Node>, bool, bool),
}

/// A parsed expression.
#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    root: Node,
}

/// What a name stands for.
enum Name {
    Field(usize),
    Fid,
}

struct Parser<'a> {
    toks: Vec<(Tok, usize)>,
    at: usize,
    len: usize,
    fields: &'a [String],
}

/// The edit distance of two short names.
fn distance(a: &[char], b: &[char]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, &x) in a.iter().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, &y) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = (diag + usize::from(x != y)).min(up + 1).min(row[j] + 1);
            diag = up;
        }
    }
    row[b.len()]
}

/// The fields that look like `name` (a typing slip, or a part of it), at most three.
fn close_fields(name: &str, fields: &[String]) -> Vec<String> {
    let low: Vec<char> = name.to_lowercase().chars().collect();
    let slack = (low.len() / 3).max(2);
    let mut found: Vec<(usize, &String)> = fields
        .iter()
        .filter_map(|f| {
            let fl: Vec<char> = f.to_lowercase().chars().collect();
            let d = distance(&low, &fl);
            let part = low.len() >= 3 && (f.to_lowercase().contains(&name.to_lowercase()));
            (d <= slack || part).then_some((if part { d.min(slack) } else { d }, f))
        })
        .collect();
    found.sort_by_key(|x| x.0);
    found.into_iter().take(3).map(|x| x.1.clone()).collect()
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.at).map(|t| &t.0)
    }

    /// The position of the next token (the end of the text when there is none).
    fn here(&self) -> usize {
        self.toks.get(self.at).map_or(self.len, |t| t.1)
    }

    fn err<T>(&self, message: impl Into<String>) -> Result<T, ParseError> {
        Err(ParseError { message: message.into(), position: self.here() })
    }

    fn keyword(&self, k: &str) -> bool {
        matches!(self.peek(), Some(Tok::Word(w)) if w.eq_ignore_ascii_case(k))
    }

    fn eat_keyword(&mut self, k: &str) -> bool {
        let yes = self.keyword(k);
        if yes {
            self.at += 1;
        }
        yes
    }

    fn describe(&self) -> String {
        match self.peek() {
            None => "the end of the expression".into(),
            Some(Tok::Num(_)) => "a number".into(),
            Some(Tok::Str(s)) => format!("the string '{s}'"),
            Some(Tok::Word(w) | Tok::Quoted(w)) => format!("'{w}'"),
            Some(Tok::Op(o)) => format!("'{o}'"),
            Some(Tok::Open) => "'('".into(),
            Some(Tok::Close) => "')'".into(),
            Some(Tok::Comma) => "','".into(),
        }
    }

    fn resolve(&self, name: &str) -> Option<Name> {
        if name == "$fid" {
            return Some(Name::Fid);
        }
        let exact = self.fields.iter().position(|f| f == name);
        let any = || self.fields.iter().position(|f| f.eq_ignore_ascii_case(name));
        match exact.or_else(any) {
            Some(k) => Some(Name::Field(k)),
            None if name.eq_ignore_ascii_case("fid") => Some(Name::Fid),
            None => None,
        }
    }

    fn or(&mut self) -> Result<Node, ParseError> {
        let mut a = self.and()?;
        while self.eat_keyword("or") {
            a = Node::Or(Box::new(a), Box::new(self.and()?));
        }
        Ok(a)
    }

    fn and(&mut self) -> Result<Node, ParseError> {
        let mut a = self.not()?;
        while self.eat_keyword("and") {
            a = Node::And(Box::new(a), Box::new(self.not()?));
        }
        Ok(a)
    }

    fn not(&mut self) -> Result<Node, ParseError> {
        if self.eat_keyword("not") {
            return Ok(Node::Not(Box::new(self.not()?)));
        }
        self.predicate()
    }

    fn predicate(&mut self) -> Result<Node, ParseError> {
        let a = self.additive()?;
        if let Some(&Tok::Op(o)) = self.peek() {
            let c = match o {
                "=" => Cmp::Eq,
                "!=" => Cmp::Ne,
                "<" => Cmp::Lt,
                "<=" => Cmp::Le,
                ">" => Cmp::Gt,
                ">=" => Cmp::Ge,
                _ => return Ok(a),
            };
            self.at += 1;
            let b = self.additive()?;
            return Ok(Node::Cmp(c, Box::new(a), Box::new(b)));
        }
        if self.eat_keyword("is") {
            let negated = self.eat_keyword("not");
            if !self.eat_keyword("null") {
                return self.err(format!("NULL is expected after IS, not {}", self.describe()));
            }
            return Ok(Node::IsNull(Box::new(a), negated));
        }
        let negated = self.keyword("not")
            && matches!(self.toks.get(self.at + 1), Some((Tok::Word(w), _))
                if ["in", "between", "like", "ilike"].iter().any(|k| w.eq_ignore_ascii_case(k)));
        if negated {
            self.at += 1;
        }
        if self.eat_keyword("in") {
            if self.peek() != Some(&Tok::Open) {
                return self.err(format!("'(' is expected after IN, not {}", self.describe()));
            }
            self.at += 1;
            let mut list = vec![self.additive()?];
            while self.peek() == Some(&Tok::Comma) {
                self.at += 1;
                list.push(self.additive()?);
            }
            if self.peek() != Some(&Tok::Close) {
                return self.err(format!("',' or ')' is expected in the IN list, not {}", self.describe()));
            }
            self.at += 1;
            return Ok(Node::In(Box::new(a), list, negated));
        }
        if self.eat_keyword("between") {
            let lo = self.additive()?;
            if !self.eat_keyword("and") {
                return self.err(format!("AND is expected in BETWEEN, not {}", self.describe()));
            }
            let hi = self.additive()?;
            return Ok(Node::Between(Box::new(a), Box::new(lo), Box::new(hi), negated));
        }
        for (k, ci) in [("like", false), ("ilike", true)] {
            if self.eat_keyword(k) {
                let p = self.additive()?;
                return Ok(Node::Like(Box::new(a), Box::new(p), ci, negated));
            }
        }
        Ok(a)
    }

    fn additive(&mut self) -> Result<Node, ParseError> {
        let mut a = self.term()?;
        while let Some(&Tok::Op(o @ ("+" | "-"))) = self.peek() {
            self.at += 1;
            let b = self.term()?;
            a = Node::Arith(if o == "+" { Arith::Add } else { Arith::Sub }, Box::new(a), Box::new(b));
        }
        Ok(a)
    }

    fn term(&mut self) -> Result<Node, ParseError> {
        let mut a = self.unary()?;
        while let Some(&Tok::Op(o @ ("*" | "/"))) = self.peek() {
            self.at += 1;
            let b = self.unary()?;
            a = Node::Arith(if o == "*" { Arith::Mul } else { Arith::Div }, Box::new(a), Box::new(b));
        }
        Ok(a)
    }

    fn unary(&mut self) -> Result<Node, ParseError> {
        match self.peek() {
            Some(&Tok::Op("-")) => {
                self.at += 1;
                Ok(Node::Neg(Box::new(self.unary()?)))
            }
            Some(&Tok::Op("+")) => {
                self.at += 1;
                self.unary()
            }
            _ => self.primary(),
        }
    }

    fn primary(&mut self) -> Result<Node, ParseError> {
        let pos = self.here();
        let Some(t) = self.peek().cloned() else {
            return self.err("a value is expected at the end of the expression");
        };
        match t {
            Tok::Num(n) => {
                self.at += 1;
                Ok(Node::Num(n))
            }
            Tok::Str(s) => {
                self.at += 1;
                Ok(Node::Str(s))
            }
            Tok::Open => {
                self.at += 1;
                let e = self.or()?;
                if self.peek() != Some(&Tok::Close) {
                    return self.err(format!("')' is expected, not {}", self.describe()));
                }
                self.at += 1;
                Ok(e)
            }
            Tok::Quoted(name) => {
                self.at += 1;
                self.field(&name, pos)
            }
            Tok::Word(w) => {
                let low = w.to_ascii_lowercase();
                match low.as_str() {
                    "null" => {
                        self.at += 1;
                        Ok(Node::Null)
                    }
                    "true" | "false" => {
                        self.at += 1;
                        Ok(Node::Bool(low == "true"))
                    }
                    "and" | "or" | "not" | "like" | "ilike" | "in" | "between" | "is" => self.err(format!(
                        "a value is expected, not {} (a field called so goes in \"double quotes\")",
                        w.to_uppercase()
                    )),
                    _ => {
                        self.at += 1;
                        self.field(&w, pos)
                    }
                }
            }
            _ => self.err(format!("a value is expected, not {}", self.describe())),
        }
    }

    fn field(&self, name: &str, pos: usize) -> Result<Node, ParseError> {
        match self.resolve(name) {
            Some(Name::Field(k)) => Ok(Node::Field(k)),
            Some(Name::Fid) => Ok(Node::Fid),
            None => {
                let close = close_fields(name, self.fields);
                let hint = match close.len() {
                    0 => String::new(),
                    _ => format!(
                        ", did you mean {}?",
                        close.iter().map(|c| format!("'{c}'")).collect::<Vec<_>>().join(" or ")
                    ),
                };
                Err(ParseError { message: format!("unknown field '{name}'{hint}"), position: pos })
            }
        }
    }
}

/// Parses `src` against a layer's `fields`.
pub fn parse(src: &str, fields: &[String]) -> Result<Expr, ParseError> {
    let toks = lex(src)?;
    if toks.is_empty() {
        return Err(ParseError { message: "the expression is empty".into(), position: 0 });
    }
    let mut p = Parser { toks, at: 0, len: src.chars().count(), fields };
    let root = p.or()?;
    if p.at < p.toks.len() {
        return p.err(format!("{} is not expected here (AND, OR or an operator?)", p.describe()));
    }
    Ok(Expr { root })
}

/// A value while evaluating: borrowed from the feature's row or the expression.
#[derive(Clone, Copy, Debug)]
enum Val<'a> {
    Null,
    Num(f64),
    /// a field's text (a number if it reads as one)
    Raw(&'a str),
    /// a string of the expression
    Text(&'a str),
    Bool(bool),
}

fn number(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

/// A text as a truth value: true, t, yes, 1, and their opposites, in any case.
fn truth_of(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "t" | "yes" | "1" => Some(true),
        "false" | "f" | "no" | "0" => Some(false),
        _ => None,
    }
}

impl Val<'_> {
    fn num(&self) -> Option<f64> {
        match *self {
            Val::Num(n) => Some(n),
            Val::Raw(s) | Val::Text(s) => number(s),
            _ => None,
        }
    }

    /// The truth value: None is NULL; what is no truth is false.
    fn tri(&self) -> Option<bool> {
        match *self {
            Val::Null => None,
            Val::Bool(b) => Some(b),
            Val::Raw(s) | Val::Text(s) => Some(truth_of(s) == Some(true)),
            Val::Num(_) => Some(false),
        }
    }

    fn text(&self) -> Option<String> {
        match *self {
            Val::Raw(s) | Val::Text(s) => Some(s.to_string()),
            Val::Num(n) if n.fract() == 0.0 && n.abs() < 1e15 => Some(format!("{}", n as i64)),
            Val::Num(n) => Some(n.to_string()),
            Val::Bool(b) => Some(if b { "true" } else { "false" }.into()),
            Val::Null => None,
        }
    }
}

/// The order of two values: Err(true) when one is NULL, Err(false) when they cannot be compared.
fn order(a: Val, b: Val) -> Result<Ordering, bool> {
    use Val::*;
    match (a, b) {
        (Null, _) | (_, Null) => Err(true),
        (Num(x), Num(y)) => x.partial_cmp(&y).ok_or(false),
        (Num(x), Raw(s) | Text(s)) => number(s).and_then(|y| x.partial_cmp(&y)).ok_or(false),
        (Raw(s) | Text(s), Num(y)) => number(s).and_then(|x| x.partial_cmp(&y)).ok_or(false),
        (Raw(s), Raw(t)) => match (number(s), number(t)) {
            (Some(x), Some(y)) => x.partial_cmp(&y).ok_or(false),
            _ => Ok(s.cmp(t)),
        },
        (Raw(s) | Text(s), Raw(t) | Text(t)) => Ok(s.cmp(t)),
        (Bool(x), Bool(y)) => Ok(x.cmp(&y)),
        (Raw(s) | Text(s), Bool(y)) => truth_of(s).map(|x| x.cmp(&y)).ok_or(false),
        (Bool(x), Raw(s) | Text(s)) => truth_of(s).map(|y| x.cmp(&y)).ok_or(false),
        _ => Err(false),
    }
}

fn compare(c: Cmp, a: Val, b: Val) -> Val<'static> {
    match order(a, b) {
        Err(true) => Val::Null,
        Err(false) => Val::Bool(false),
        Ok(o) => Val::Bool(match c {
            Cmp::Eq => o == Ordering::Equal,
            Cmp::Ne => o != Ordering::Equal,
            Cmp::Lt => o == Ordering::Less,
            Cmp::Le => o != Ordering::Greater,
            Cmp::Gt => o == Ordering::Greater,
            Cmp::Ge => o != Ordering::Less,
        }),
    }
}

fn from_tri(t: Option<bool>) -> Val<'static> {
    t.map_or(Val::Null, Val::Bool)
}

/// `text` matches the LIKE `pattern`: `%` any run, `_` one character.
fn like(text: &str, pattern: &str, ignore_case: bool) -> bool {
    let fold = |s: &str| -> Vec<char> {
        if ignore_case { s.chars().flat_map(char::to_lowercase).collect() } else { s.chars().collect() }
    };
    let (t, p) = (fold(text), fold(pattern));
    let (mut i, mut j) = (0, 0);
    let mut back: Option<(usize, usize)> = None; // after the last '%': where it resumes in the pattern and the text
    while i < t.len() {
        if j < p.len() && p[j] == '%' {
            back = Some((j + 1, i));
            j += 1;
        } else if j < p.len() && (p[j] == '_' || p[j] == t[i]) {
            i += 1;
            j += 1;
        } else if let Some((pj, ti)) = back {
            back = Some((pj, ti + 1));
            (j, i) = (pj, ti + 1);
        } else {
            return false;
        }
    }
    p[j..].iter().all(|&c| c == '%')
}

impl Node {
    fn eval<'a>(&'a self, row: &'a [String], fid: i64) -> Val<'a> {
        match self {
            Node::Num(n) => Val::Num(*n),
            Node::Str(s) => Val::Text(s),
            Node::Null => Val::Null,
            Node::Bool(b) => Val::Bool(*b),
            Node::Field(k) => match row.get(*k) {
                Some(s) if !s.is_empty() => Val::Raw(s),
                _ => Val::Null,
            },
            Node::Fid => Val::Num(fid as f64),
            Node::Neg(a) => a.eval(row, fid).num().map_or(Val::Null, |n| Val::Num(-n)),
            Node::Arith(op, a, b) => {
                let (Some(x), Some(y)) = (a.eval(row, fid).num(), b.eval(row, fid).num()) else { return Val::Null };
                let r = match op {
                    Arith::Add => x + y,
                    Arith::Sub => x - y,
                    Arith::Mul => x * y,
                    Arith::Div => x / y,
                };
                if r.is_finite() { Val::Num(r) } else { Val::Null }
            }
            Node::Cmp(c, a, b) => compare(*c, a.eval(row, fid), b.eval(row, fid)),
            Node::And(a, b) => {
                let x = a.eval(row, fid).tri();
                if x == Some(false) {
                    return Val::Bool(false);
                }
                from_tri(match (x, b.eval(row, fid).tri()) {
                    (_, Some(false)) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                })
            }
            Node::Or(a, b) => {
                let x = a.eval(row, fid).tri();
                if x == Some(true) {
                    return Val::Bool(true);
                }
                from_tri(match (x, b.eval(row, fid).tri()) {
                    (_, Some(true)) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                })
            }
            Node::Not(a) => from_tri(a.eval(row, fid).tri().map(|b| !b)),
            Node::IsNull(a, negated) => Val::Bool(matches!(a.eval(row, fid), Val::Null) != *negated),
            Node::In(a, list, negated) => {
                let x = a.eval(row, fid);
                if matches!(x, Val::Null) {
                    return Val::Null;
                }
                let found = list.iter().any(|n| order(x, n.eval(row, fid)) == Ok(Ordering::Equal));
                Val::Bool(found != *negated)
            }
            Node::Between(a, lo, hi, negated) => {
                let x = a.eval(row, fid);
                let (l, h) = (lo.eval(row, fid), hi.eval(row, fid));
                if [x, l, h].iter().any(|v| matches!(v, Val::Null)) {
                    return Val::Null;
                }
                let inside =
                    order(x, l).is_ok_and(|o| o != Ordering::Less) && order(x, h).is_ok_and(|o| o != Ordering::Greater);
                Val::Bool(inside != *negated)
            }
            Node::Like(a, p, ignore_case, negated) => {
                let (Some(t), Some(p)) = (a.eval(row, fid).text(), p.eval(row, fid).text()) else { return Val::Null };
                Val::Bool(like(&t, &p, *ignore_case) != *negated)
            }
        }
    }
}

impl Expr {
    /// Whether a feature with these fields' texts (a short row: the missing ones are NULL) and FID is selected.
    pub fn eval(&self, values: &[String], fid: i64) -> bool {
        self.root.eval(values, fid).tri() == Some(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields() -> Vec<String> {
        ["n", "kind", "Area Ha", "use", "flag"].map(String::from).to_vec()
    }

    fn row(n: &str, kind: &str, area: &str, usage: &str) -> Vec<String> {
        [n, kind, area, usage, ""].map(String::from).to_vec()
    }

    fn run(src: &str, r: &[String]) -> bool {
        parse(src, &fields()).unwrap_or_else(|e| panic!("{src}: {e}")).eval(r, 7)
    }

    fn fail(src: &str) -> ParseError {
        parse(src, &fields()).unwrap_err()
    }

    #[test]
    fn comparisons_and_quoting() {
        let r = row("6", "a", "12.5", "pasture");
        for (src, want) in [
            ("n = 6", true),
            ("n == 6.0", true),
            ("n != 6", false),
            ("n <> 5", true),
            ("n < 6", false),
            ("n <= 6", true),
            ("n > 5", true),
            ("n >= 7", false),
            ("kind = 'a'", true),
            ("kind = 'A'", false),
            ("KIND = 'a'", true),
            ("\"Area Ha\" > 10", true),
            ("\"area ha\" > 13", false),
            ("use = 'pasture'", true),
            ("kind = 'it''s'", false),
            ("'a' = kind", true),
            ("n = '6'", true),
            ("n = 1e1", false),
            ("n > .5", true),
        ] {
            assert_eq!(run(src, &r), want, "{src}");
        }
        let q = row("1", "it's", "", "");
        assert!(run("kind = 'it''s'", &q));
    }

    #[test]
    fn fid_names() {
        let r = row("1", "a", "", "");
        assert!(run("$fid = 7", &r));
        assert!(run("fid = 7", &r));
        assert!(run("FID > 6", &r));
        assert!(!run("$fid = 8", &r));
        // a field called fid wins over the id; $fid is still the id
        let f = vec!["fid".to_string()];
        let e = parse("fid = 'x' AND $fid = 7", &f).unwrap();
        assert!(e.eval(&["x".to_string()], 7));
        assert!(!e.eval(&["y".to_string()], 7));
    }

    #[test]
    fn precedence() {
        let r = row("6", "a", "", "x");
        // AND binds tighter than OR: true OR (false AND false)
        assert!(run("n = 6 OR n = 1 AND kind = 'z'", &r));
        assert!(!run("(n = 6 OR n = 1) AND kind = 'z'", &r));
        // NOT binds tighter than AND
        assert!(run("NOT n = 1 AND kind = 'a'", &r));
        assert!(!run("NOT (n = 6 AND kind = 'a')", &r));
        assert!(run("not not n = 6", &r));
        // arithmetic before comparison, * before +
        assert!(run("n + 2 * 3 = 12", &r));
        assert!(run("(n + 2) * 3 = 24", &r));
        assert!(run("-n = -6", &r));
        assert!(run("n - -2 = 8", &r));
        assert!(run("n / 4 = 1.5", &r));
        assert!(run("n * 2 > 11 and n * 2 < 13", &r));
        assert!(run("2 + 2 = 4 AND TRUE", &r));
    }

    #[test]
    fn in_between_like_null() {
        let r = row("6", "Abc", "", "pasture");
        for (src, want) in [
            ("kind IN ('Abc', 'x')", true),
            ("kind NOT IN ('Abc')", false),
            ("kind not in ('x', 'y')", true),
            ("n IN (1, 6, 9)", true),
            ("n IN (1, 2)", false),
            ("n BETWEEN 6 AND 7", true),
            ("n BETWEEN 7 AND 9", false),
            ("n NOT BETWEEN 7 AND 9", true),
            ("n between 1 and 5 or kind = 'Abc'", true),
            ("kind LIKE 'Ab%'", true),
            ("kind LIKE 'ab%'", false),
            ("kind ILIKE 'ab%'", true),
            ("kind LIKE 'A_c'", true),
            ("kind LIKE 'A_'", false),
            ("kind LIKE '%b%'", true),
            ("kind LIKE '%'", true),
            ("kind LIKE 'Abc'", true),
            ("kind NOT LIKE 'Z%'", true),
            ("kind NOT ILIKE 'a%'", false),
            ("use LIKE '%ure'", true),
            ("use LIKE 'p%a%e'", true),
            ("n LIKE '6'", true),
            ("\"Area Ha\" IS NULL", true),
            ("\"Area Ha\" IS NOT NULL", false),
            ("n IS NOT NULL", true),
            ("flag IS NULL", true),
            ("NULL IS NULL", true),
        ] {
            assert_eq!(run(src, &r), want, "{src}");
        }
    }

    #[test]
    fn like_wildcards() {
        assert!(like("", "%", false));
        assert!(like("", "", false));
        assert!(!like("a", "", false));
        assert!(like("abcabc", "%bc", false));
        assert!(like("abcabd", "a%b_", false));
        assert!(!like("abc", "a_", false));
        assert!(like("ABC", "a%", true));
        assert!(!like("ABC", "a%", false));
        assert!(like("aXXb", "a%%b", false));
        assert!(like("é", "_", false));
    }

    #[test]
    fn null_handling() {
        // the area is empty: NULL
        let r = row("", "a", "", "");
        for (src, want) in [
            ("n = 1", false),
            ("n != 1", false),
            ("n < 1", false),
            ("NOT n = 1", false),
            ("NOT (n > 1)", false),
            ("n = n", false),
            ("n = NULL", false),
            ("n IS NULL", true),
            ("n IN (1, 2)", false),
            ("n NOT IN (1, 2)", false),
            ("n BETWEEN 1 AND 5", false),
            ("n LIKE '%'", false),
            ("n + 1 = 1", false),
            ("n + 1 IS NULL", true),
            // three values: true OR NULL is true, false AND NULL is false
            ("n = 1 OR kind = 'a'", true),
            ("n = 1 OR kind = 'b'", false),
            ("n = 1 AND kind = 'b'", false),
            ("NOT (n = 1 AND kind = 'b')", true),
            ("NOT (n = 1 OR kind = 'b')", false),
            ("n IS NULL OR n > 5", true),
            ("kind IN ('a', NULL)", true),
            ("kind IN ('b', NULL)", false),
        ] {
            assert_eq!(run(src, &r), want, "{src}");
        }
        // a row shorter than the fields: the missing ones are NULL
        let e = parse("flag IS NULL AND kind = 'a'", &fields()).unwrap();
        assert!(e.eval(&["1".to_string(), "a".to_string()], 0));
    }

    #[test]
    fn numbers_and_text() {
        let r = row("10", "9", "abc", "");
        for (src, want) in [
            ("n > 9", true),
            ("n > kind", true),         // both numbers: 10 > 9
            ("\"Area Ha\" > 5", false), // not a number: false, not an error
            ("\"Area Ha\" < 5", false),
            ("\"Area Ha\" != 5", false),
            ("\"Area Ha\" = 'abc'", true),
            ("\"Area Ha\" > kind", true), // not both numbers: as text
            ("n > '9'", false),           // a string: as text, '10' < '9'
            ("\"Area Ha\" + 1 IS NULL", true),
            ("n / 0 IS NULL", true),
            ("TRUE", true),
            ("FALSE", false),
            ("TRUE = TRUE", true),
            ("(n > 5) = TRUE", true),
            ("(n > 50) = FALSE", true),
            ("(n > 5) AND (kind < 10)", true),
        ] {
            assert_eq!(run(src, &r), want, "{src}");
        }
        // a flag as text
        let f = vec!["on".to_string()];
        let e = parse("on = TRUE", &f).unwrap();
        assert!(e.eval(&["yes".to_string()], 0));
        assert!(!e.eval(&["no".to_string()], 0));
        assert!(!e.eval(&["maybe".to_string()], 0));
        // an expression that is no truth value selects nothing
        assert!(!run("n + 1", &r));
        assert!(!run("5", &r));
    }

    #[test]
    fn errors_with_positions() {
        let e = fail("area > 10");
        assert_eq!((e.position, e.message.as_str()), (0, "unknown field 'area', did you mean 'Area Ha'?"));
        let e = fail("n > 5 AND knid = 'a'");
        assert_eq!(e.position, 10);
        assert!(e.message.contains("unknown field 'knid'") && e.message.contains("'kind'"), "{e}");
        let e = fail("n > ");
        assert_eq!(e.position, 4);
        assert!(e.message.contains("end of the expression"), "{e}");
        let e = fail("");
        assert_eq!(e.position, 0);
        let e = fail("   ");
        assert_eq!(e.position, 0);
        let e = fail("(n > 5");
        assert_eq!(e.position, 6);
        assert!(e.message.contains("')'"), "{e}");
        let e = fail("n > 5)");
        assert_eq!(e.position, 5);
        let e = fail("kind = 'abc");
        assert_eq!(e.position, 7);
        assert!(e.message.contains("string"), "{e}");
        let e = fail("\"abc");
        assert_eq!(e.position, 0);
        let e = fail("n > 5 n");
        assert_eq!(e.position, 6);
        let e = fail("n = 1 = 2");
        assert_eq!(e.position, 6);
        let e = fail("n @ 5");
        assert_eq!(e.position, 2);
        let e = fail("n IS 5");
        assert_eq!(e.position, 5);
        let e = fail("n IN 5");
        assert_eq!(e.position, 5);
        let e = fail("n IN (1, 2");
        assert_eq!(e.position, 10);
        let e = fail("n BETWEEN 1 OR 2");
        assert_eq!(e.position, 12);
        let e = fail("n = 5a");
        assert_eq!(e.position, 4);
        let e = fail("n = and");
        assert_eq!(e.position, 4);
        let e = fail("n ! 3");
        assert_eq!(e.position, 2);
        assert_eq!(fail("n >").to_string(), "a value is expected at the end of the expression (at character 4)");
        // far from every field: no suggestion
        assert_eq!(fail("zzzzzzzz = 1").message, "unknown field 'zzzzzzzz'");
    }
}
