//! RFC-4180 CSV reading/writing with quoting, type inference, streaming chunks and
//! hard resource limits (max file size, rows, columns, field length) so that
//! untrusted files cannot exhaust memory.

use crate::frame::{Column, DataFrame};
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
    let mut r = BufReader::new(std::fs::File::open(path)?);
    read_csv_from(&mut r, opt)
}

/// Read CSV from any reader.
pub fn read_csv_from<R: Read>(r: R, opt: &CsvOptions) -> Result<DataFrame> {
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
