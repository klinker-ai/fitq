//! Canonical ASCII JSON (FITQ 2.0 spec §1.2): object keys sorted by Unicode
//! code point, separators `","` and `":"`, `ensure_ascii` string escaping.
//!
//! Container v2 logical records contain zero floating-point literals (the
//! `unit` field is replaced by its binary32 hex string before serialization),
//! so a float number is an error here rather than an ambiguity.

use serde_json::Value;

/// Serialize `v` in canonical form. Errors on non-finite or float numbers.
pub fn canon(v: &Value) -> Result<String, String> {
    let mut out = String::new();
    write_value(v, &mut out)?;
    Ok(out)
}

fn write_value(v: &Value, out: &mut String) -> Result<(), String> {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                return Err(format!("floating-point literal not allowed: {n}"));
            }
        }
        Value::String(s) => write_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            // UTF-8 byte order is Unicode code point order.
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(k, out);
                out.push(':');
                write_value(&map[*k], out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{09}' => out.push_str("\\t"),
            '\u{0A}' => out.push_str("\\n"),
            '\u{0C}' => out.push_str("\\f"),
            '\u{0D}' => out.push_str("\\r"),
            ' '..='~' => out.push(ch),
            c => {
                let o = c as u32;
                if o > 0xFFFF {
                    let o = o - 0x10000;
                    out.push_str(&format!(
                        "\\u{:04x}\\u{:04x}",
                        0xD800 | (o >> 10),
                        0xDC00 | (o & 0x3FF)
                    ));
                } else {
                    out.push_str(&format!("\\u{:04x}", o));
                }
            }
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_order_and_separators() {
        let v = json!({"b": 1, "a": [true, null, "x"]});
        assert_eq!(canon(&v).unwrap(), r#"{"a":[true,null,"x"],"b":1}"#);
    }

    #[test]
    fn string_escaping_is_ascii() {
        let v = json!("a\"b\\c\u{1}é\u{1F600}");
        assert_eq!(
            canon(&v).unwrap(),
            r#""a\"b\\c\u0001\u00e9\ud83d\ude00""#
        );
    }

    #[test]
    fn floats_are_refused() {
        assert!(canon(&json!({"unit": 0.75})).is_err());
    }
}
