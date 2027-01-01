//! JSON parsing that rejects duplicate object keys at any depth.
//!
//! `serde_json`'s default map visitor keeps the last duplicate key; the FITQ
//! reference readers refuse them (a duplicated tensor name in a shard header
//! would otherwise silently overwrite the first record).

use std::collections::HashSet;
use std::fmt;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

struct NoDup(Value);

impl<'de> Deserialize<'de> for NoDup {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct V;

        impl<'de> Visitor<'de> for V {
            type Value = NoDup;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON value without duplicate object keys")
            }

            fn visit_bool<E>(self, v: bool) -> Result<NoDup, E> {
                Ok(NoDup(Value::Bool(v)))
            }
            fn visit_i64<E>(self, v: i64) -> Result<NoDup, E> {
                Ok(NoDup(Value::from(v)))
            }
            fn visit_u64<E>(self, v: u64) -> Result<NoDup, E> {
                Ok(NoDup(Value::from(v)))
            }
            fn visit_f64<E>(self, v: f64) -> Result<NoDup, E> {
                Ok(NoDup(Value::from(v)))
            }
            fn visit_str<E>(self, v: &str) -> Result<NoDup, E>
            where
                E: de::Error,
            {
                Ok(NoDup(Value::String(v.to_string())))
            }
            fn visit_unit<E>(self) -> Result<NoDup, E> {
                Ok(NoDup(Value::Null))
            }
            fn visit_none<E>(self) -> Result<NoDup, E> {
                Ok(NoDup(Value::Null))
            }
            fn visit_some<D>(self, deserializer: D) -> Result<NoDup, D::Error>
            where
                D: Deserializer<'de>,
            {
                NoDup::deserialize(deserializer)
            }
            fn visit_seq<A>(self, mut seq: A) -> Result<NoDup, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element::<NoDup>()? {
                    items.push(item.0);
                }
                Ok(NoDup(Value::Array(items)))
            }
            fn visit_map<A>(self, mut map: A) -> Result<NoDup, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut obj = serde_json::Map::new();
                let mut seen = HashSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!("duplicate key {key:?}")));
                    }
                    let value = map.next_value::<NoDup>()?;
                    obj.insert(key, value.0);
                }
                Ok(NoDup(Value::Object(obj)))
            }
        }

        deserializer.deserialize_any(V)
    }
}

/// Parse JSON bytes, refusing duplicate object keys at any depth.
pub fn from_slice_no_dup(bytes: &[u8]) -> Result<Value, String> {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let value = NoDup::deserialize(&mut de).map_err(|e| e.to_string())?;
    de.end().map_err(|e| e.to_string())?;
    Ok(value.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_keys_are_refused_at_any_depth() {
        assert!(from_slice_no_dup(br#"{"a": 1, "a": 2}"#).is_err());
        assert!(from_slice_no_dup(br#"{"outer": {"x": 1, "x": 2}}"#).is_err());
        assert!(from_slice_no_dup(br#"[{"k": 1}, {"k": 2, "k": 3}]"#).is_err());
    }

    #[test]
    fn distinct_keys_parse() {
        let v = from_slice_no_dup(br#"{"a": 1, "b": [true, null, 2.5], "c": {"d": "x"}}"#).unwrap();
        assert_eq!(v["a"], 1);
        assert_eq!(v["b"][0], true);
        assert_eq!(v["c"]["d"], "x");
    }
}
