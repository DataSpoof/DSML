//! RFC-4180 CSV reading/writing with quoting, type inference, streaming chunks and
//! hard resource limits (max file size, rows, columns, field length) so that
//! untrusted files cannot exhaust memory.

use crate::frame::{Column, DataFrame};
use dsml_core::parallel::{default_threads, par_map};
use dsml_core::{DsmlError, Result};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

/// Reader options and limits.
#[derive(Clone, Debug)]
pub struct CsvOptions {
    pub delimiter: u8,
    pub has_header: bool,
    pub na_values: Vec<String>,
    pub max_rows: usize,
    pub max_cols: usize,
    pub max_field_len: usize,
    pub max_bytes: u64,
}

impl Default for CsvOptions {
    fn default() -> Self {
        CsvOptions {
            delimiter: b',',
            has_header: true,
            na_values: vec![
                "NA".into(),
                "N/A".into(),
                "NaN".into(),
                "null".into(),
                "None".into(),
                "?".into(),
            ],
            max_rows: 50_000_000,
            max_cols: 100_000,
            max_field_len: 1 << 20,
            max_bytes: 64 << 30,
        }
    }
}

/// Parse one logical record (may span lines when quoted) from a buffered reader.
fn read_record<R: BufRead>(
    r: &mut R,
    opt: &CsvOptions,
    line_no: &mut usize,
) -> Result<Option<Vec<String>>> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut line = String::new();
    let mut started = false;
    loop {
        line.clear();
        let n = r.read_line(&mut line)?;
        if n == 0 {
            if in_quotes {
                return Err(DsmlError::invalid(format!(
                    "CSV line {}: unterminated quoted field",
                    line_no
                )));
            }
            if !started {
                return Ok(None);
            }
            fields.push(std::mem::take(&mut field));
            return Ok(Some(fields));
        }
        *line_no += 1;
        started = true;
        let bytes = line.trim_end_matches(['\n', '\r']).as_bytes().to_vec();
        let had_newline = line.ends_with('\n');
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if in_quotes {
                if b == b'"' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                        field.push('"');
                        i += 1;
                    } else {
                        in_quotes = false;
                    }
                } else {
                    // push UTF-8 safely: find char boundary
                    let s = std::str::from_utf8(&bytes[i..]).map_err(|_| {
                        DsmlError::invalid(format!("CSV line {line_no}: invalid UTF-8"))
                    })?;
                    let ch = s.chars().next().expect("non-empty");
                    field.push(ch);
                    i += ch.len_utf8() - 1;
                }
            } else if b == b'"' && field.is_empty() {
                in_quotes = true;
            } else if b == opt.delimiter {
                fields.push(std::mem::take(&mut field));
            } else {
                let s = std::str::from_utf8(&bytes[i..]).map_err(|_| {
                    DsmlError::invalid(format!("CSV line {line_no}: invalid UTF-8"))
                })?;
                let ch = s.chars().next().expect("non-empty");
                field.push(ch);
                i += ch.len_utf8() - 1;
            }
            if field.len() > opt.max_field_len {
                return Err(DsmlError::resource(format!(
                    "CSV line {line_no}: field longer than {} bytes",
                    opt.max_field_len
                )));
            }
            i += 1;
        }
        if in_quotes {
            if had_newline {
                field.push('\n');
            }
            continue;
        }
        fields.push(std::mem::take(&mut field));
        if fields.len() > opt.max_cols {
            return Err(DsmlError::resource(format!(
                "CSV line {line_no}: more than {} columns",
                opt.max_cols
            )));
        }
        return Ok(Some(fields));
    }
}

fn build_frame(header: Vec<String>, rows: Vec<Vec<String>>, opt: &CsvOptions) -> Result<DataFrame> {
    let ncols = header.len();
    let mut cols: Vec<Vec<String>> = vec![Vec::with_capacity(rows.len()); ncols];
    for row in rows {
        for (c, v) in row.into_iter().enumerate() {
            cols[c].push(v);
        }
    }
    let na: Vec<&str> = opt.na_values.iter().map(|s| s.as_str()).collect();
    DataFrame::from_columns(
        header
            .into_iter()
            .zip(cols)
            .map(|(h, c)| (h, Column::infer(c, &na)))
            .collect(),
    )
}

fn header_and_rows<R: BufRead>(
    r: &mut R,
    opt: &CsvOptions,
    limit: usize,
    line_no: &mut usize,
    header: &mut Option<Vec<String>>,
) -> Result<Vec<Vec<String>>> {
    if header.is_none() {
        match read_record(r, opt, line_no)? {
            None => return Ok(vec![]),
            Some(first) => {
                if opt.has_header {
                    let mut h: Vec<String> =
                        first.into_iter().map(|s| s.trim().to_string()).collect();
                    // de-duplicate / fill empty header names
                    for i in 0..h.len() {
                        if h[i].is_empty() {
                            h[i] = format!("column_{i}");
                        }
                        let base = h[i].clone();
                        let mut k = 1;
                        while h[..i].contains(&h[i]) {
                            h[i] = format!("{base}.{k}");
                            k += 1;
                        }
                    }
                    *header = Some(h);
                } else {
                    *header = Some((0..first.len()).map(|i| format!("column_{i}")).collect());
                    return Ok(std::iter::once(first)
                        .chain(collect_rows(
                            r,
                            opt,
                            limit - 1,
                            line_no,
                            header.as_ref().expect("set").len(),
                        )?)
                        .collect());
                }
            }
        }
    }
    collect_rows(r, opt, limit, line_no, header.as_ref().expect("set").len())
}

fn collect_rows<R: BufRead>(
    r: &mut R,
    opt: &CsvOptions,
    limit: usize,
    line_no: &mut usize,
    ncols: usize,
) -> Result<Vec<Vec<String>>> {
    let mut rows = Vec::new();
    while rows.len() < limit {
        match read_record(r, opt, line_no)? {
            None => break,
            Some(rec) if rec.len() == 1 && rec[0].is_empty() => continue, // blank line
            Some(rec) => {
                if rec.len() != ncols {
                    return Err(DsmlError::invalid(format!(
                        "CSV line {}: expected {ncols} fields, found {}",
                        line_no,
                        rec.len()
                    )));
                }
                rows.push(rec);
            }
        }
    }
    Ok(rows)
}

/// Read a whole CSV file into a DataFrame.
pub fn read_csv(path: impl AsRef<Path>, opt: &CsvOptions) -> Result<DataFrame> {
    let size = std::fs::metadata(path.as_ref())?.len();
    if size > opt.max_bytes {
        return Err(DsmlError::resource(format!(
            "CSV file is {size} bytes, limit {}",
            opt.max_bytes
        )));
    }
    parse_bytes(read_file(path.as_ref(), size)?, opt)
}

/// Read a whole file of known `size`, in parallel positioned reads for large files.
fn read_file(path: &Path, size: u64) -> Result<Vec<u8>> {
    let file = std::fs::File::open(path)?;
    let size = usize::try_from(size).map_err(|_| DsmlError::resource("file too large"))?;
    #[cfg(any(unix, windows))]
    if size >= 16 << 20 {
        const PIECE: usize = 8 << 20;
        let mut buf = vec![0u8; size];
        let errors = std::sync::Mutex::new(Vec::new());
        dsml_core::parallel::par_chunks_mut(&mut buf, PIECE, |k, chunk| {
            let mut off = 0;
            while off < chunk.len() {
                let pos = (k * PIECE + off) as u64;
                #[cfg(unix)]
                let r = std::os::unix::fs::FileExt::read_at(&file, &mut chunk[off..], pos);
                #[cfg(windows)]
                let r = std::os::windows::fs::FileExt::seek_read(&file, &mut chunk[off..], pos);
                match r {
                    Ok(0) => {
                        errors
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(std::io::Error::new(
                                std::io::ErrorKind::UnexpectedEof,
                                "file shrank while reading",
                            ));
                        return;
                    }
                    Ok(n) => off += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(e) => {
                        errors.lock().unwrap_or_else(|e| e.into_inner()).push(e);
                        return;
                    }
                }
            }
        });
        if let Some(e) = errors.into_inner().unwrap_or_else(|e| e.into_inner()).pop() {
            return Err(e.into());
        }
        return Ok(buf);
    }
    let mut buf = Vec::with_capacity(size);
    (&file).read_to_end(&mut buf)?;
    Ok(buf)
}

/// Read CSV from any reader (the whole input is loaded, then parsed in parallel).
pub fn read_csv_from<R: Read>(r: R, opt: &CsvOptions) -> Result<DataFrame> {
    read_all_and_parse(r, opt)
}

/// The record-at-a-time reader (as used by [`CsvChunks`]); the reference the fast
/// parser is tested against.
#[cfg(test)]
fn read_csv_reference<R: Read>(r: R, opt: &CsvOptions) -> Result<DataFrame> {
    let mut br = BufReader::new(r.take(opt.max_bytes));
    let mut header = None;
    let mut line_no = 0;
    let rows = header_and_rows(&mut br, opt, opt.max_rows, &mut line_no, &mut header)?;
    if rows.len() == opt.max_rows && read_record(&mut br, opt, &mut line_no)?.is_some() {
        return Err(DsmlError::resource(format!(
            "CSV has more than {} rows; use CsvChunks for streaming",
            opt.max_rows
        )));
    }
    build_frame(header.unwrap_or_default(), rows, opt)
}

/// Read CSV from a string.
pub fn read_csv_str(s: &str, opt: &CsvOptions) -> Result<DataFrame> {
    read_csv_from(s.as_bytes(), opt)
}

/// Streaming reader yielding DataFrames of at most `chunk_rows` rows (out-of-core processing).
pub struct CsvChunks<R: Read> {
    reader: BufReader<R>,
    opt: CsvOptions,
    chunk_rows: usize,
    header: Option<Vec<String>>,
    line_no: usize,
    done: bool,
}

impl CsvChunks<std::fs::File> {
    pub fn open(path: impl AsRef<Path>, opt: CsvOptions, chunk_rows: usize) -> Result<Self> {
        Ok(Self::new(std::fs::File::open(path)?, opt, chunk_rows))
    }
}

impl<R: Read> CsvChunks<R> {
    pub fn new(r: R, opt: CsvOptions, chunk_rows: usize) -> Self {
        CsvChunks {
            reader: BufReader::new(r),
            opt,
            chunk_rows: chunk_rows.max(1),
            header: None,
            line_no: 0,
            done: false,
        }
    }
}

impl<R: Read> Iterator for CsvChunks<R> {
    type Item = Result<DataFrame>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let rows = match header_and_rows(
            &mut self.reader,
            &self.opt,
            self.chunk_rows,
            &mut self.line_no,
            &mut self.header,
        ) {
            Ok(r) => r,
            Err(e) => {
                self.done = true;
                return Some(Err(e));
            }
        };
        if rows.is_empty() {
            self.done = true;
            return None;
        }
        if rows.len() < self.chunk_rows {
            self.done = true;
        }
        Some(build_frame(
            self.header.clone().unwrap_or_default(),
            rows,
            &self.opt,
        ))
    }
}

fn quote(s: &str, delim: char) -> String {
    if s.contains(delim) || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Neutralise spreadsheet formula injection (=, +, -, @ prefixes) in text cells.
fn csv_injection_safe(s: &str) -> String {
    if s.starts_with(['=', '+', '-', '@', '\t', '\r']) && s.parse::<f64>().is_err() {
        format!("'{s}")
    } else {
        s.to_string()
    }
}

/// Write a DataFrame as CSV (text cells are protected against formula injection).
pub fn write_csv<W: Write>(df: &DataFrame, w: &mut W) -> Result<()> {
    writeln!(
        w,
        "{}",
        df.names()
            .iter()
            .map(|n| quote(n, ','))
            .collect::<Vec<_>>()
            .join(",")
    )?;
    for r in 0..df.nrows() {
        let cells: Vec<String> = df
            .columns()
            .iter()
            .map(|c| match c {
                Column::Numeric(v) => {
                    if v[r].is_nan() {
                        String::new()
                    } else {
                        v[r].to_string()
                    }
                }
                Column::Categorical(v) => v[r]
                    .as_deref()
                    .map(|s| quote(&csv_injection_safe(s), ','))
                    .unwrap_or_default(),
            })
            .collect();
        writeln!(w, "{}", cells.join(","))?;
    }
    Ok(())
}

// ---------------------------------------------------------------- fast whole-file path
//
// `read_csv` / `read_csv_from` load the input once and parse it at the byte level:
// unquoted fields are borrowed slices of the buffer (no allocation per cell), a file
// without quote characters is split at line boundaries and parsed on all cores, and
// type inference runs per column in parallel. The record rules are exactly those of
// `read_record` (which `CsvChunks` still uses for streaming): quotes open only at the
// start of a field, `""` escapes a quote, trailing `\r`/`\n` runs end a line, quoted
// newlines become `\n`, blank lines are skipped, and every limit is enforced.

use std::borrow::Cow;

/// Bytes per parallel parse chunk (quote-free files only).
const PARSE_CHUNK: usize = 1 << 20;

/// Whether the `\r` run at `i` ends the physical line (followed by `\n` or the end).
fn cr_run_ends_line(b: &[u8], mut i: usize) -> bool {
    while i < b.len() && b[i] == b'\r' {
        i += 1;
    }
    i == b.len() || b[i] == b'\n'
}

/// Skip the line terminator at `i` (a `\r` run then an optional `\n`).
fn skip_eol(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i] == b'\r' {
        i += 1;
    }
    if i < b.len() && b[i] == b'\n' {
        i += 1;
    }
    i
}

/// Parse one record starting at byte `i`; returns the fields and the index after the
/// record. `line` is the 1-based number of the record's first physical line and is
/// advanced past any quoted newlines.
fn parse_one<'a>(
    text: &'a str,
    mut i: usize,
    opt: &CsvOptions,
    line: &mut usize,
    fields: &mut Vec<Cow<'a, str>>,
) -> Result<usize> {
    let b = text.as_bytes();
    let d = opt.delimiter;
    fields.clear();
    loop {
        let field: Cow<'a, str> = if i < b.len() && b[i] == b'"' {
            // quoted field, then any literal continuation up to the delimiter
            let mut s = String::new();
            i += 1;
            loop {
                if i >= b.len() {
                    return Err(DsmlError::invalid(format!(
                        "CSV line {line}: unterminated quoted field"
                    )));
                }
                match b[i] {
                    b'"' => {
                        if i + 1 < b.len() && b[i + 1] == b'"' {
                            s.push('"');
                            i += 2;
                        } else {
                            i += 1;
                            break;
                        }
                    }
                    b'\n' => {
                        s.push('\n');
                        *line += 1;
                        i += 1;
                    }
                    b'\r' if cr_run_ends_line(b, i) => {
                        i = skip_eol(b, i);
                        if i < b.len() || b[i - 1] == b'\n' {
                            s.push('\n');
                            *line += 1;
                        }
                    }
                    _ => {
                        let j = b[i..]
                            .iter()
                            .position(|&c| matches!(c, b'"' | b'\n' | b'\r'))
                            .map_or(b.len(), |p| i + p);
                        let j = if j == i { i + 1 } else { j };
                        s.push_str(&text[i..j]);
                        i = j;
                    }
                }
                if s.len() > opt.max_field_len {
                    return Err(DsmlError::resource(format!(
                        "CSV line {line}: field longer than {} bytes",
                        opt.max_field_len
                    )));
                }
            }
            let j = field_end(b, i, d);
            s.push_str(&text[i..j]);
            i = j;
            Cow::Owned(s)
        } else {
            let j = field_end(b, i, d);
            let f = Cow::Borrowed(&text[i..j]);
            i = j;
            f
        };
        if field.len() > opt.max_field_len {
            return Err(DsmlError::resource(format!(
                "CSV line {line}: field longer than {} bytes",
                opt.max_field_len
            )));
        }
        fields.push(field);
        if i < b.len() && b[i] == d {
            i += 1;
            continue;
        }
        // end of line or input
        if fields.len() > opt.max_cols {
            return Err(DsmlError::resource(format!(
                "CSV line {line}: more than {} columns",
                opt.max_cols
            )));
        }
        return Ok(skip_eol(b, i));
    }
}

/// End of an unquoted field run starting at `i`: the next delimiter, `\n`, or a `\r`
/// run that ends the line.
fn field_end(b: &[u8], mut i: usize, d: u8) -> usize {
    while i < b.len() {
        let c = b[i];
        if c == d || c == b'\n' || (c == b'\r' && cr_run_ends_line(b, i)) {
            break;
        }
        i += 1;
    }
    i
}

/// Parse the records of `text[start..end]` (which begins at a record boundary on
/// physical line `line0 + 1`) into column-major cells.
fn parse_span<'a>(
    text: &'a str,
    (start, end): (usize, usize),
    line0: usize,
    ncols: usize,
    opt: &CsvOptions,
) -> Result<Vec<Vec<Cow<'a, str>>>> {
    let span = &text[..end];
    let mut cols: Vec<Vec<Cow<'a, str>>> = (0..ncols).map(|_| Vec::new()).collect();
    let mut fields = Vec::with_capacity(ncols);
    let (mut i, mut line) = (start, line0);
    while i < end {
        line += 1;
        let rec_line = line;
        i = parse_one(span, i, opt, &mut line, &mut fields)?;
        if fields.len() == 1 && fields[0].is_empty() {
            continue; // blank line
        }
        if fields.len() != ncols {
            return Err(DsmlError::invalid(format!(
                "CSV line {}: expected {ncols} fields, found {}",
                line.max(rec_line),
                fields.len()
            )));
        }
        for (c, f) in cols.iter_mut().zip(fields.drain(..)) {
            c.push(f);
        }
    }
    Ok(cols)
}

fn header_names(first: Vec<String>, has_header: bool) -> Vec<String> {
    if !has_header {
        return (0..first.len()).map(|i| format!("column_{i}")).collect();
    }
    let mut h: Vec<String> = first.into_iter().map(|s| s.trim().to_string()).collect();
    // de-duplicate / fill empty header names
    for i in 0..h.len() {
        if h[i].is_empty() {
            h[i] = format!("column_{i}");
        }
        let base = h[i].clone();
        let mut k = 1;
        while h[..i].contains(&h[i]) {
            h[i] = format!("{base}.{k}");
            k += 1;
        }
    }
    h
}

/// `Column::infer` on borrowed cells: numeric parsing without copying the text.
fn infer_column(cells: Vec<Cow<'_, str>>, na: &[&str]) -> Column {
    let is_na = |s: &str| s.is_empty() || na.iter().any(|n| n.eq_ignore_ascii_case(s));
    let mut nums = Vec::with_capacity(cells.len());
    let mut any_value = false;
    let mut numeric = true;
    for c in &cells {
        let t = c.trim();
        if is_na(t) {
            nums.push(f64::NAN);
        } else if let Ok(v) = t.parse::<f64>() {
            nums.push(v);
            any_value = true;
        } else {
            numeric = false;
            break;
        }
    }
    if numeric && any_value {
        return Column::Numeric(nums);
    }
    Column::Categorical(
        cells
            .into_iter()
            .map(|c| {
                if is_na(c.trim()) {
                    None
                } else {
                    Some(c.into_owned())
                }
            })
            .collect(),
    )
}

/// Cells of one column within one parse chunk: numbers parsed on the fly (NaN for
/// NA; the flag records whether any cell was a real value), or raw text.
enum ColAcc<'a> {
    Num(Vec<f64>, bool),
    Text(Vec<Cow<'a, str>>),
}

/// NA test with the same rules as [`Column::infer`].
struct NaRule<'n> {
    na: &'n [&'n str],
    /// Whether some NA marker itself parses as a number (e.g. `-999`): then every
    /// cell must be checked against the list before parsing.
    numeric_marker: bool,
}

impl NaRule<'_> {
    fn is_na(&self, t: &str) -> bool {
        t.is_empty() || self.na.iter().any(|n| n.eq_ignore_ascii_case(t))
    }
    /// The cell as a number (NaN for NA), or `None` if it is text.
    #[inline]
    fn number(&self, cell: &str) -> Option<f64> {
        let t = cell.trim();
        if self.numeric_marker && self.is_na(t) {
            return Some(f64::NAN);
        }
        match t.parse::<f64>() {
            Ok(v) if v.is_finite() => Some(v),
            // "nan", "inf", ... might be NA markers; check the list for those
            Ok(v) => Some(if self.is_na(t) { f64::NAN } else { v }),
            Err(_) => self.is_na(t).then_some(f64::NAN),
        }
    }
}

/// Like [`parse_span`], but numbers are parsed as the records are read, so numeric
/// columns never hold per-cell strings. Columns in `text_cols` keep their raw cells;
/// returns `Ok(Err(c))` when column `c` turns out to be text (the caller re-parses
/// the chunk with `c` marked as text).
fn parse_span_typed<'a>(
    text: &'a str,
    (start, end): (usize, usize),
    line0: usize,
    ncols: usize,
    opt: &CsvOptions,
    rule: &NaRule<'_>,
    text_cols: &[bool],
) -> Result<std::result::Result<Vec<ColAcc<'a>>, usize>> {
    let span = &text[..end];
    let guess = (end - start) / (8 * ncols).max(1);
    let mut cols: Vec<ColAcc<'a>> = text_cols
        .iter()
        .map(|&t| {
            if t {
                ColAcc::Text(Vec::with_capacity(guess))
            } else {
                ColAcc::Num(Vec::with_capacity(guess), false)
            }
        })
        .collect();
    let mut fields = Vec::with_capacity(ncols);
    let (mut i, mut line) = (start, line0);
    while i < end {
        line += 1;
        let rec_line = line;
        i = parse_one(span, i, opt, &mut line, &mut fields)?;
        if fields.len() == 1 && fields[0].is_empty() {
            continue; // blank line
        }
        if fields.len() != ncols {
            return Err(DsmlError::invalid(format!(
                "CSV line {}: expected {ncols} fields, found {}",
                line.max(rec_line),
                fields.len()
            )));
        }
        for (c, (acc, f)) in cols.iter_mut().zip(fields.drain(..)).enumerate() {
            match acc {
                ColAcc::Text(v) => v.push(f),
                ColAcc::Num(v, any) => match rule.number(&f) {
                    Some(x) => {
                        *any |= !x.is_nan() || !rule.is_na(f.trim());
                        v.push(x);
                    }
                    None => return Ok(Err(c)),
                },
            }
        }
    }
    Ok(Ok(cols))
}

/// Fast path of [`parse_text`] for quote-free bodies: chunks are parsed in parallel
/// straight into typed columns. Returns `None` when a column is numeric in some
/// chunks and text in others (the caller then uses the general path, which keeps
/// the original text of every cell).
#[allow(clippy::too_many_arguments)]
fn parse_typed(
    text: &str,
    spans: &[(usize, usize)],
    line0: &[usize],
    header: Vec<String>,
    opt: &CsvOptions,
    rule: &NaRule<'_>,
) -> Result<Option<DataFrame>> {
    let ncols = header.len();
    let jobs: Vec<usize> = (0..spans.len()).collect();
    let parts = par_map(&jobs, default_threads(), |&k| -> Result<Vec<ColAcc<'_>>> {
        let mut text_cols = vec![false; ncols];
        loop {
            match parse_span_typed(text, spans[k], line0[k], ncols, opt, rule, &text_cols)? {
                Ok(cols) => return Ok(cols),
                Err(c) => text_cols[c] = true,
            }
        }
    });
    let mut parts = parts.into_iter().collect::<Result<Vec<_>>>()?;
    let rows: usize = parts
        .iter()
        .map(|p| match p.first() {
            Some(ColAcc::Num(v, _)) => v.len(),
            Some(ColAcc::Text(v)) => v.len(),
            None => 0,
        })
        .sum();
    if rows > opt.max_rows {
        return Err(DsmlError::resource(format!(
            "CSV has more than {} rows; use CsvChunks for streaming",
            opt.max_rows
        )));
    }
    // regroup chunk pieces by column
    let mut by_col: Vec<Vec<ColAcc<'_>>> = (0..ncols)
        .map(|_| Vec::with_capacity(parts.len()))
        .collect();
    for part in parts.iter_mut() {
        for (c, acc) in part.drain(..).enumerate() {
            by_col[c].push(acc);
        }
    }
    let mixed = by_col.iter().any(|pieces| {
        let text = pieces
            .iter()
            .filter(|a| matches!(a, ColAcc::Text(_)))
            .count();
        text > 0 && text < pieces.len()
    });
    if mixed {
        return Ok(None);
    }
    let slots: Vec<std::sync::Mutex<Vec<ColAcc<'_>>>> =
        by_col.into_iter().map(std::sync::Mutex::new).collect();
    let columns = par_map(&slots, default_threads(), |m| {
        let pieces = std::mem::take(&mut *m.lock().unwrap_or_else(|e| e.into_inner()));
        let mut nums = Vec::with_capacity(rows);
        let mut cells = Vec::new();
        let mut any = false;
        let mut numeric = true;
        for acc in pieces {
            match acc {
                ColAcc::Num(v, a) => {
                    nums.extend_from_slice(&v);
                    any |= a;
                }
                ColAcc::Text(v) => {
                    numeric = false;
                    cells.extend(v);
                }
            }
        }
        if numeric {
            if any {
                Column::Numeric(nums)
            } else {
                Column::Categorical(vec![None; nums.len()])
            }
        } else {
            infer_column(cells, rule.na)
        }
    });
    Ok(Some(DataFrame::from_columns(
        header.into_iter().zip(columns).collect(),
    )?))
}

/// Parse a whole CSV text into a DataFrame (see the section comment).
fn parse_text(text: &str, opt: &CsvOptions) -> Result<DataFrame> {
    let b = text.as_bytes();
    let mut line = 0;
    let mut first = Vec::new();
    if b.is_empty() {
        return DataFrame::from_columns(vec![]);
    }
    line += 1;
    let after_first = parse_one(text, 0, opt, &mut line, &mut first)?;
    let first: Vec<String> = first.into_iter().map(Cow::into_owned).collect();
    let header = header_names(first.clone(), opt.has_header);
    let ncols = header.len();
    let (body_start, body_line) = if opt.has_header {
        (after_first, line)
    } else {
        (0, 0)
    };
    // spans of whole records: parallel only when no quote can hide a newline
    let quote_free = !b[body_start..].contains(&b'"');
    let mut spans = vec![];
    if quote_free && b.len() - body_start > 2 * PARSE_CHUNK {
        let mut s = body_start;
        while s < b.len() {
            let target = (s + PARSE_CHUNK).min(b.len());
            let e = if target == b.len() {
                b.len()
            } else {
                b[target..]
                    .iter()
                    .position(|&c| c == b'\n')
                    .map_or(b.len(), |p| target + p + 1)
            };
            spans.push((s, e));
            s = e;
        }
    } else {
        spans.push((body_start, b.len()));
    }
    // physical line number before each span
    let newlines: Vec<usize> = par_map(
        &spans,
        if spans.len() > 1 {
            default_threads()
        } else {
            1
        },
        |&(s, e)| b[s..e].iter().filter(|&&c| c == b'\n').count(),
    );
    let mut line0 = Vec::with_capacity(spans.len());
    let mut acc = body_line;
    for n in &newlines {
        line0.push(acc);
        acc += n;
    }
    let na: Vec<&str> = opt.na_values.iter().map(|s| s.as_str()).collect();
    if spans.len() > 1 {
        let rule = NaRule {
            na: &na,
            numeric_marker: na.iter().any(|m| m.trim().parse::<f64>().is_ok()),
        };
        if let Some(df) = parse_typed(text, &spans, &line0, header.clone(), opt, &rule)? {
            return Ok(df);
        }
    }
    let threads = if spans.len() > 1 {
        default_threads()
    } else {
        1
    };
    let jobs: Vec<usize> = (0..spans.len()).collect();
    let parts = par_map(&jobs, threads, |&k| {
        parse_span(text, spans[k], line0[k], ncols, opt)
    });
    let mut cols: Vec<Vec<Cow<'_, str>>> = (0..ncols).map(|_| Vec::new()).collect();
    for part in parts {
        for (c, p) in cols.iter_mut().zip(part?) {
            c.extend(p);
        }
    }
    let rows = cols.first().map_or(0, Vec::len);
    if rows > opt.max_rows {
        return Err(DsmlError::resource(format!(
            "CSV has more than {} rows; use CsvChunks for streaming",
            opt.max_rows
        )));
    }
    let threads = if rows * ncols > 100_000 {
        default_threads()
    } else {
        1
    };
    let mut slots: Vec<Option<Vec<Cow<'_, str>>>> = cols.into_iter().map(Some).collect();
    let taken: Vec<std::sync::Mutex<Option<Vec<Cow<'_, str>>>>> = slots
        .iter_mut()
        .map(|s| std::sync::Mutex::new(s.take()))
        .collect();
    let columns = par_map(&taken, threads, |m| {
        let cells = m
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        infer_column(cells, &na)
    });
    DataFrame::from_columns(header.into_iter().zip(columns).collect())
}

/// Read up to `max_bytes` from `r`, validate UTF-8 and parse.
fn read_all_and_parse<R: Read>(r: R, opt: &CsvOptions) -> Result<DataFrame> {
    let mut buf = Vec::new();
    r.take(opt.max_bytes).read_to_end(&mut buf)?;
    parse_bytes(buf, opt)
}

/// Validate UTF-8 and parse.
fn parse_bytes(buf: Vec<u8>, opt: &CsvOptions) -> Result<DataFrame> {
    let text = match std::str::from_utf8(&buf) {
        Ok(t) => t,
        Err(e) => {
            let line = 1 + buf[..e.valid_up_to()]
                .iter()
                .filter(|&&c| c == b'\n')
                .count();
            return Err(DsmlError::invalid(format!(
                "CSV line {line}: invalid UTF-8"
            )));
        }
    };
    parse_text(text, opt)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parse_quotes_types_and_chunks() {
        let s = "a,b,c\n1,\"x, y\",2.5\n2,\"he said \"\"hi\"\"\",NA\n3,\"multi\nline\",4\n";
        let df = read_csv_str(s, &CsvOptions::default()).unwrap();
        assert_eq!(df.nrows(), 3);
        assert_eq!(
            df.column("a").unwrap().as_numeric().unwrap(),
            &[1.0, 2.0, 3.0]
        );
        let b = df.column("b").unwrap().as_categorical().unwrap();
        assert_eq!(b[0].as_deref(), Some("x, y"));
        assert_eq!(b[1].as_deref(), Some("he said \"hi\""));
        assert_eq!(b[2].as_deref(), Some("multi\nline"));
        assert!(df.column("c").unwrap().as_numeric().unwrap()[1].is_nan());
        let chunks: Vec<DataFrame> = CsvChunks::new(s.as_bytes(), CsvOptions::default(), 2)
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].nrows() + chunks[1].nrows(), 3);
        let mut out = Vec::new();
        write_csv(&df, &mut out).unwrap();
        let back =
            read_csv_str(std::str::from_utf8(&out).unwrap(), &CsvOptions::default()).unwrap();
        assert_eq!(back.column("b").unwrap(), df.column("b").unwrap());
        assert!(read_csv_str("a,b\n1\n", &CsvOptions::default()).is_err());
        let lim = CsvOptions {
            max_rows: 1,
            ..Default::default()
        };
        assert!(read_csv_str("a\n1\n2\n", &lim).is_err());
    }
    #[test]
    fn fast_parser_matches_reference_reader() {
        let cases = [
            "a,b,c\n1,\"x, y\",2.5\n2,\"he said \"\"hi\"\"\",NA\n3,\"multi\nline\",4\n",
            "a,b\r\n1,2\r\n\r\n3,4\r\n",
            "a,b\n1,2\n3,4",
            "a,b\n1,\"q\"tail\n2,ab\"c\n",
            "a,b\n\"\",x\n\"\"\"\",y\n",
            "a,b\n1,\"crlf\r\ninside\"\n2,z\n",
            "a,b\n1,mid\rcr\n2,end\r\r\n",
            "x\n\n\n5\n",
            ",a,a\n1,2,3\n",
            "a,b\n1,2,3\n",
            "a,b\n1,\"open\n",
            "a;b\n1;2,5\n",
            "a,b\n1,NA\nnull,?\n",
            "a,b\n1,2\n,\n",
            "a\n 1 \n2\n",
            "a,b\n1,2\n3",
            "",
            "only_header\n",
            "a,b\n1,\"x\"\"\n",
        ];
        for (k, case) in cases.iter().enumerate() {
            for has_header in [true, false] {
                let mut opt = CsvOptions {
                    has_header,
                    ..Default::default()
                };
                if case.contains(';') {
                    opt.delimiter = b';';
                }
                let fast = read_csv_str(case, &opt);
                let reference = read_csv_reference(case.as_bytes(), &opt);
                match (fast, reference) {
                    // Debug output compares NaN cells as equal
                    (Ok(a), Ok(b)) => assert_eq!(
                        format!("{a:?}"),
                        format!("{b:?}"),
                        "case {k} header={has_header}"
                    ),
                    (Err(_), Err(_)) => {}
                    (a, b) => panic!("case {k} header={has_header}: {a:?} vs {b:?}"),
                }
            }
        }
        // large quote-free input takes the parallel path
        let mut big = String::from("x,y,label\n");
        for i in 0..200_000 {
            big.push_str(&format!("{},{}.5,c{}\n", i, i % 97, i % 3));
        }
        let opt = CsvOptions::default();
        let fast = read_csv_str(&big, &opt).unwrap();
        assert_eq!(fast, read_csv_reference(big.as_bytes(), &opt).unwrap()); // no NaN here
        assert_eq!(fast.nrows(), 200_000);
        // typed fast path: NA markers, numeric-looking markers, late text, all-NA
        let mut wide = String::from("a,b,c,d,e\n");
        for i in 0..150_000 {
            let b = if i % 7 == 0 {
                "NA".to_string()
            } else {
                format!("{}.25", i % 13)
            };
            let c = if i == 149_000 {
                "late-text".to_string()
            } else {
                format!("{i}")
            };
            let d = if i % 5 == 0 { "-999" } else { "nan" };
            wide.push_str(&format!("{i},{b},{c},{d}, \n"));
        }
        for marker in [false, true] {
            let mut o = CsvOptions::default();
            if marker {
                o.na_values.push("-999".into());
            }
            let fast = read_csv_str(&wide, &o).unwrap();
            let reference = read_csv_reference(wide.as_bytes(), &o).unwrap();
            assert_eq!(
                format!("{fast:?}"),
                format!("{reference:?}"),
                "marker={marker}"
            );
        }
        // errors report the right physical line from any chunk
        big.push_str("1,2\n");
        let e = read_csv_str(&big, &opt).unwrap_err().to_string();
        assert!(e.contains("line 200002"), "{e}");
        let lim = CsvOptions {
            max_field_len: 3,
            ..Default::default()
        };
        assert!(read_csv_str("a\n\"abcdef\"\n", &lim).is_err());
        assert!(read_csv_from(&[0x61u8, 0x0a, 0xff, 0x0a][..], &opt).is_err());
    }

    #[test]
    fn formula_injection_is_neutralised() {
        let df = DataFrame::from_columns(vec![(
            "t".into(),
            Column::Categorical(vec![Some("=cmd()".into())]),
        )])
        .unwrap();
        let mut out = Vec::new();
        write_csv(&df, &mut out).unwrap();
        assert!(String::from_utf8(out).unwrap().contains("'=cmd()"));
    }
}
