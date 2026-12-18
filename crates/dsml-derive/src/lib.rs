//! `#[derive(State)]` — generates `dsml_core::state::Stateful` for structs and enums.
//!
//! Written against the compiler's built-in `proc_macro` API only (no `syn`/`quote`), so DSML keeps
//! zero third-party dependencies. Supported:
//!
//! * structs with named fields, tuple structs and unit structs;
//! * enums with unit, tuple and struct variants;
//! * `#[state(skip)]` on a field, which is not saved and is restored with `Default::default()`;
//! * `#[state(default)]` on a field, which is saved but falls back to `Default::default()` when
//!   loading an artifact written before the field existed;
//! * `#[state(after_load = "method")]` on the type, which calls `self.method()` after loading
//!   (for example to rebuild a search index).
//!
//! Generic types are rejected with a clear compile error.

use proc_macro::{Delimiter, Spacing, TokenStream, TokenTree};

#[proc_macro_derive(State, attributes(state))]
pub fn derive_state(input: TokenStream) -> TokenStream {
    match expand(input) {
        Ok(code) => code.parse().expect("dsml-derive generated invalid code"),
        Err(msg) => format!("compile_error!({msg:?});")
            .parse()
            .expect("compile_error"),
    }
}

struct Field {
    name: String, // ident for named fields, index for tuple fields
    skip: bool,
    /// `#[state(default)]`: saved, but restored with `Default::default()` when an older
    /// artifact does not have it (lets new fields be added without breaking old files).
    default: bool,
}

enum Shape {
    Named(Vec<Field>),
    Tuple(Vec<Field>),
    Unit,
}

struct Variant {
    name: String,
    shape: Shape,
}

/// Parse `#[state(...)]` content into flags.
fn state_attr(group: &proc_macro::Group) -> Option<Vec<TokenTree>> {
    let toks: Vec<TokenTree> = group.stream().into_iter().collect();
    match (toks.first(), toks.get(1)) {
        (Some(TokenTree::Ident(i)), Some(TokenTree::Group(g)))
            if i.to_string() == "state" && g.delimiter() == Delimiter::Parenthesis =>
        {
            Some(g.stream().into_iter().collect())
        }
        _ => None,
    }
}

/// Split a token list on top-level commas, treating `<...>` as nesting (but not `->`).
fn split_commas(tokens: Vec<TokenTree>) -> Vec<Vec<TokenTree>> {
    let mut out = vec![vec![]];
    let mut depth = 0i32;
    let mut prev_dash = false;
    for t in tokens {
        if let TokenTree::Punct(p) = &t {
            let c = p.as_char();
            if c == '<' {
                depth += 1;
            } else if c == '>' && !prev_dash {
                depth -= 1;
            } else if c == ',' && depth == 0 {
                out.push(vec![]);
                prev_dash = false;
                continue;
            }
            prev_dash = c == '-' && p.spacing() == Spacing::Joint;
        } else {
            prev_dash = false;
        }
        out.last_mut().expect("non-empty").push(t);
    }
    out.retain(|v| !v.is_empty());
    out
}

/// Strip leading attributes (recording `skip` / `default`) and visibility;
/// return ((skip, default), rest).
fn strip_attrs_vis(seg: Vec<TokenTree>) -> Result<((bool, bool), Vec<TokenTree>), String> {
    let mut skip = false;
    let mut default = false;
    let mut i = 0;
    while i < seg.len() {
        match (&seg[i], seg.get(i + 1)) {
            (TokenTree::Punct(p), Some(TokenTree::Group(g)))
                if p.as_char() == '#' && g.delimiter() == Delimiter::Bracket =>
            {
                if let Some(args) = state_attr(g) {
                    for a in args {
                        match a {
                            TokenTree::Ident(id) if id.to_string() == "skip" => skip = true,
                            TokenTree::Ident(id) if id.to_string() == "default" => default = true,
                            TokenTree::Punct(_) => {}
                            other => {
                                return Err(format!("unknown #[state(...)] field option `{other}`"))
                            }
                        }
                    }
                }
                i += 2;
            }
            (TokenTree::Ident(id), next) if id.to_string() == "pub" => {
                i += 1;
                if let Some(TokenTree::Group(g)) = next {
                    if g.delimiter() == Delimiter::Parenthesis {
                        i += 1;
                    }
                }
            }
            _ => break,
        }
    }
    Ok(((skip, default), seg[i..].to_vec()))
}

fn parse_fields(group: &proc_macro::Group) -> Result<Shape, String> {
    let segs = split_commas(group.stream().into_iter().collect());
    match group.delimiter() {
        Delimiter::Brace => {
            let mut fields = vec![];
            for seg in segs {
                let ((skip, default), rest) = strip_attrs_vis(seg)?;
                match rest.first() {
                    Some(TokenTree::Ident(id)) => fields.push(Field {
                        name: id.to_string(),
                        skip,
                        default,
                    }),
                    _ => return Err("could not parse a named field".into()),
                }
            }
            Ok(Shape::Named(fields))
        }
        Delimiter::Parenthesis => {
            let mut fields = vec![];
            for (i, seg) in segs.into_iter().enumerate() {
                let ((skip, default), _) = strip_attrs_vis(seg)?;
                fields.push(Field {
                    name: i.to_string(),
                    skip,
                    default,
                });
            }
            Ok(Shape::Tuple(fields))
        }
        _ => Err("unsupported field group".into()),
    }
}

fn to_state_fields(fields: &[Field], access: impl Fn(&Field) -> String) -> String {
    let mut s = String::from("::std::vec![");
    for f in fields.iter().filter(|f| !f.skip) {
        s += &format!(
            "(::std::string::String::from({:?}), ::dsml_core::state::Stateful::to_state({})?),",
            f.name,
            access(f)
        );
    }
    s + "]"
}

fn from_state_named(fields: &[Field], src: &str) -> String {
    fields
        .iter()
        .map(|f| {
            if f.skip {
                format!("{}: ::std::default::Default::default(),", f.name)
            } else if f.default {
                format!(
                    "{}: ::dsml_core::state::get_field_or_default({src}, {:?})?,",
                    f.name, f.name
                )
            } else {
                format!(
                    "{}: ::dsml_core::state::get_field({src}, {:?})?,",
                    f.name, f.name
                )
            }
        })
        .collect()
}

fn from_state_tuple(fields: &[Field], src: &str) -> String {
    fields
        .iter()
        .map(|f| {
            if f.skip {
                "::std::default::Default::default(),".to_string()
            } else if f.default {
                format!(
                    "::dsml_core::state::get_field_or_default({src}, {:?})?,",
                    f.name
                )
            } else {
                format!("::dsml_core::state::get_field({src}, {:?})?,", f.name)
            }
        })
        .collect()
}

fn expand(input: TokenStream) -> Result<String, String> {
    let toks: Vec<TokenTree> = input.into_iter().collect();
    let mut after_load: Option<String> = None;
    let mut i = 0;
    // container attributes and visibility
    loop {
        match (toks.get(i), toks.get(i + 1)) {
            (Some(TokenTree::Punct(p)), Some(TokenTree::Group(g))) if p.as_char() == '#' => {
                if let Some(args) = state_attr(g) {
                    let mut it = args.into_iter();
                    while let Some(t) = it.next() {
                        if let TokenTree::Ident(id) = &t {
                            if id.to_string() == "after_load" {
                                it.next(); // '='
                                match it.next() {
                                    Some(TokenTree::Literal(l)) => {
                                        after_load =
                                            Some(l.to_string().trim_matches('"').to_string())
                                    }
                                    _ => {
                                        return Err(
                                            "expected #[state(after_load = \"method\")]".into()
                                        )
                                    }
                                }
                            } else {
                                return Err(format!("unknown #[state(...)] option `{id}`"));
                            }
                        }
                    }
                }
                i += 2;
            }
            (Some(TokenTree::Ident(id)), next) if id.to_string() == "pub" => {
                i += 1;
                if let Some(TokenTree::Group(g)) = next {
                    if g.delimiter() == Delimiter::Parenthesis {
                        i += 1;
                    }
                }
            }
            _ => break,
        }
    }
    let kind = match toks.get(i) {
        Some(TokenTree::Ident(k)) => k.to_string(),
        _ => return Err("#[derive(State)] expects a struct or enum".into()),
    };
    let name = match toks.get(i + 1) {
        Some(TokenTree::Ident(n)) => n.to_string(),
        _ => return Err("#[derive(State)]: missing type name".into()),
    };
    if let Some(TokenTree::Punct(p)) = toks.get(i + 2) {
        if p.as_char() == '<' {
            return Err(format!("#[derive(State)] does not support generic types (`{name}`); implement Stateful by hand"));
        }
    }
    let body_group = toks[i + 2..].iter().find_map(|t| match t {
        TokenTree::Group(g) if g.delimiter() != Delimiter::Bracket => Some(g.clone()),
        _ => None,
    });
    let finish = |expr: String| match &after_load {
        Some(m) => format!("{{ let mut __v = {expr}; __v.{m}(); ::std::result::Result::Ok(__v) }}"),
        None => format!("::std::result::Result::Ok({expr})"),
    };
    let (to, from) = match kind.as_str() {
        "struct" => {
            let shape = match body_group {
                Some(g) => parse_fields(&g)?,
                None => Shape::Unit,
            };
            match shape {
                Shape::Named(fields) => (
                    format!(
                        "::std::result::Result::Ok(::dsml_core::state::State::Map({}))",
                        to_state_fields(&fields, |f| format!("&self.{}", f.name))
                    ),
                    finish(format!("{name} {{ {} }}", from_state_named(&fields, "__s"))),
                ),
                Shape::Tuple(fields) => (
                    format!(
                        "::std::result::Result::Ok(::dsml_core::state::State::Map({}))",
                        to_state_fields(&fields, |f| format!("&self.{}", f.name))
                    ),
                    finish(format!("{name}({})", from_state_tuple(&fields, "__s"))),
                ),
                Shape::Unit => (
                    "::std::result::Result::Ok(::dsml_core::state::State::Null)".to_string(),
                    finish(name.clone()),
                ),
            }
        }
        "enum" => {
            let g = body_group.ok_or("enum without a body")?;
            let mut variants = vec![];
            for seg in split_commas(g.stream().into_iter().collect()) {
                let (_, rest) = strip_attrs_vis(seg)?;
                let vname = match rest.first() {
                    Some(TokenTree::Ident(id)) => id.to_string(),
                    _ => return Err("could not parse an enum variant".into()),
                };
                let shape = match rest.get(1) {
                    Some(TokenTree::Group(g)) => parse_fields(g)?,
                    _ => Shape::Unit,
                };
                variants.push(Variant { name: vname, shape });
            }
            let mut to = String::from("match self {");
            let mut from = String::from("match __s.variant()? {");
            for v in &variants {
                let tag = format!("(::std::string::String::from(\"$variant\"), ::dsml_core::state::State::Str(::std::string::String::from({:?})))", v.name);
                match &v.shape {
                    Shape::Unit => {
                        to += &format!("{name}::{} => ::std::result::Result::Ok(::dsml_core::state::State::Map(::std::vec![{tag}])),", v.name);
                        from +=
                            &format!("{:?} => {},", v.name, finish(format!("{name}::{}", v.name)));
                    }
                    Shape::Named(fields) => {
                        let binds: Vec<String> = fields.iter().map(|f| f.name.clone()).collect();
                        to += &format!(
                            "{name}::{} {{ {} }} => {{ let mut __m = {}; __m.insert(0, {tag}); ::std::result::Result::Ok(::dsml_core::state::State::Map(__m)) }},",
                            v.name,
                            binds.join(", "),
                            to_state_fields(fields, |f| f.name.clone())
                        );
                        from += &format!(
                            "{:?} => {},",
                            v.name,
                            finish(format!(
                                "{name}::{} {{ {} }}",
                                v.name,
                                from_state_named(fields, "__s")
                            ))
                        );
                    }
                    Shape::Tuple(fields) => {
                        let binds: Vec<String> =
                            fields.iter().map(|f| format!("__f{}", f.name)).collect();
                        to += &format!(
                            "{name}::{}({}) => {{ let mut __m = {}; __m.insert(0, {tag}); ::std::result::Result::Ok(::dsml_core::state::State::Map(__m)) }},",
                            v.name,
                            binds.join(", "),
                            to_state_fields(fields, |f| format!("__f{}", f.name))
                        );
                        from += &format!(
                            "{:?} => {},",
                            v.name,
                            finish(format!(
                                "{name}::{}({})",
                                v.name,
                                from_state_tuple(fields, "__s")
                            ))
                        );
                    }
                }
            }
            to += "}";
            from += &format!(
                "__other => ::std::result::Result::Err(::dsml_core::DsmlError::invalid(::std::format!(\"corrupt model state: unknown {name} variant `{{}}`\", __other))),}}"
            );
            (to, from)
        }
        other => return Err(format!("#[derive(State)] does not support `{other}`")),
    };
    Ok(format!(
        "#[automatically_derived]
        #[allow(unused_variables, clippy::all)]
        impl ::dsml_core::state::Stateful for {name} {{
            fn to_state(&self) -> ::dsml_core::Result<::dsml_core::state::State> {{ {to} }}
            fn from_state(__s: &::dsml_core::state::State) -> ::dsml_core::Result<Self> {{ {from} }}
        }}"
    ))
}
