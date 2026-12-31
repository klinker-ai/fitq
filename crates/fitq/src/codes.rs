//! The unified 15-code `fq` ladder (FITQ 2.0 spec §2).
//!
//! Every code name identifies one exact mathematical formula forever. The
//! tables here are the frozen values from the specification; decoding always
//! uses the per-tensor `unit` stored in the manifest, never the informative
//! defaults below.

/// Frozen FITQ 32-bit hash constant tables (spec §2).
pub const K0: [u32; 4] = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423];
pub const K1: [u32; 4] = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37];

/// Coarse extraction family, spec §2.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// `fq0p5`: 2-bit lanes, values 0..3.
    V16Lin,
    /// `fq0p75`: 2-bit lanes mapped {0,1,2,3} -> {0,1,1,2}.
    V16Tern,
    /// `fq1`: nibble lanes, values 0..15.
    U4V8,
    /// `fq1p25`, `fq1p5`, `fq1p75`, `fq3`, `fq3p5`: nibble sum, values 0..30.
    Q2,
    /// `fq2` .. `fq5p5`: nibble sum plus low nibbles, values 0..45.
    Q3,
    /// `fq6`: double nibble sum, values 0..60.
    Q4,
}

impl Family {
    /// Maximum coarse value `c` of the family.
    pub fn coarse_max(self) -> u32 {
        match self {
            Family::V16Lin => 3,
            Family::V16Tern => 2,
            Family::U4V8 => 15,
            Family::Q2 => 30,
            Family::Q3 => 45,
            Family::Q4 => 60,
        }
    }
}

/// One immutable code of the ladder.
#[derive(Debug, Clone, Copy)]
pub struct Code {
    pub name: &'static str,
    pub family: Family,
    /// Values `V` produced per ring step.
    pub v: u32,
    /// Coarse circular window width in bits, `L`.
    pub l: u32,
    /// Coarse bits per step, `kS_c`.
    pub ks_c: u32,
    /// Fine bits per value, `f_bits`.
    pub f_bits: u32,
    /// Coarse scale `sc` in the vernier combination `q = sc*c + delta*f`.
    pub sc: u32,
    /// Fine scale `delta`.
    pub delta: u32,
    /// `W`: uint32 words per 256-value tile.
    pub words: usize,
    /// Maximum emitted code value `q`.
    pub q_max: u32,
    /// Exact mathematical `centre` (always exactly representable in f32).
    pub centre: f32,
    /// Informative default `unit`; decoders must use the stored record value.
    pub unit: f32,
}

impl Code {
    /// Ring steps per 256-value tile, `256 / V`.
    pub fn n_steps(&self) -> u32 {
        256 / self.v
    }

    /// Effective bits per step, `kS = kS_c + V * f_bits`.
    pub fn ks(&self) -> u32 {
        self.ks_c + self.v * self.f_bits
    }

    /// Bits-per-weight of the code (`kS / V`).
    pub fn bpw(&self) -> f32 {
        self.ks() as f32 / self.v as f32
    }

    /// Maximum fine value `2^f_bits - 1`.
    pub fn fine_max(&self) -> u32 {
        (1 << self.f_bits) - 1
    }

    /// The stored default `unit` as raw IEEE-754 binary32 bits.
    pub fn unit_bits(&self) -> u32 {
        self.unit.to_bits()
    }
}

macro_rules! code {
    ($name:literal, $family:ident, $v:expr, $l:expr, $ks_c:expr, $f:expr, $sc:expr, $delta:expr, $w:expr, $q_max:expr, $centre:expr, $unit_bits:expr) => {
        Code {
            name: $name,
            family: Family::$family,
            v: $v,
            l: $l,
            ks_c: $ks_c,
            f_bits: $f,
            sc: $sc,
            delta: $delta,
            words: $w,
            q_max: $q_max,
            centre: $centre,
            unit: f32::from_bits($unit_bits),
        }
    };
}

/// The 15 codes of FITQ 2.0, `fq0p5` .. `fq6` (spec §2 table).
/// A `static` (not `const`) so lookups share one address.
pub static CODES: [Code; 15] = [
    code!("fq0p5", V16Lin, 16, 32, 8, 0, 1, 0, 4, 3, 1.5, 0x3F40BFF2),
    code!("fq0p75", V16Tern, 16, 32, 12, 0, 1, 0, 6, 2, 1.0, 0x3FA43882),
    code!("fq1", U4V8, 8, 32, 8, 0, 1, 0, 8, 15, 7.5, 0x3E56958A),
    code!("fq1p25", Q2, 8, 32, 10, 0, 1, 0, 10, 30, 15.0, 0x3E18AD25),
    code!("fq1p5", Q2, 8, 32, 12, 0, 1, 0, 12, 30, 15.0, 0x3E19EED5),
    code!("fq1p75", Q2, 4, 32, 7, 0, 1, 0, 14, 30, 15.0, 0x3E24ED9B),
    code!("fq2", Q3, 4, 32, 8, 0, 1, 0, 16, 45, 22.5, 0x3E004030),
    code!("fq2p5", Q3, 4, 32, 10, 0, 1, 0, 20, 45, 22.5, 0x3E05617A),
    code!("fq3", Q2, 4, 32, 8, 1, 1, 8, 24, 38, 19.0, 0x3E18A01C),
    code!("fq3p5", Q2, 4, 24, 6, 2, 1, 4, 28, 42, 21.0, 0x3E14F4B8),
    code!("fq4", Q3, 4, 32, 8, 2, 1, 4, 32, 57, 28.5, 0x3DF62ACF),
    code!("fq4p5", Q3, 4, 32, 10, 2, 1, 4, 36, 57, 28.5, 0x3DFCE181),
    code!("fq5", Q3, 4, 32, 8, 3, 4, 7, 40, 229, 114.5, 0x3D073D59),
    code!("fq5p5", Q3, 4, 24, 6, 4, 3, 4, 44, 195, 97.5, 0x3D1DDC2B),
    code!("fq6", Q4, 4, 32, 8, 4, 3, 4, 48, 240, 120.0, 0x3D116618),
];

/// Look up a code by its immutable name. Legacy `t2`..`t6` names are illegal
/// in container version 2 and return `None` here; manifest validation refuses
/// them explicitly.
pub fn by_name(name: &str) -> Option<&'static Code> {
    CODES.iter().find(|c| c.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_roundtrip() {
        for (i, c) in CODES.iter().enumerate() {
            assert!(CODES[..i].iter().all(|o| o.name != c.name));
            assert!(std::ptr::eq(by_name(c.name).unwrap(), c));
        }
        assert!(by_name("t4").is_none());
        assert!(by_name("fq7").is_none());
    }

    #[test]
    fn words_match_tile_bit_count() {
        // W * 32 == n_steps * kS for every code (spec §2 table, §3).
        for c in &CODES {
            assert_eq!(
                c.words as u32 * 32,
                c.n_steps() * c.ks(),
                "{}",
                c.name
            );
        }
    }

    #[test]
    fn q_max_matches_vernier_combination() {
        // q_max == sc * coarse_max + delta * fine_max (spec §2.1).
        for c in &CODES {
            assert_eq!(
                c.q_max,
                c.sc * c.family.coarse_max() + c.delta * c.fine_max(),
                "{}",
                c.name
            );
        }
    }

    #[test]
    fn default_unit_bits_match_spec() {
        let expected = [
            ("fq0p5", 0x3F40BFF2),
            ("fq0p75", 0x3FA43882),
            ("fq1", 0x3E56958A),
            ("fq1p25", 0x3E18AD25),
            ("fq1p5", 0x3E19EED5),
            ("fq1p75", 0x3E24ED9B),
            ("fq2", 0x3E004030),
            ("fq2p5", 0x3E05617A),
            ("fq3", 0x3E18A01C),
            ("fq3p5", 0x3E14F4B8),
            ("fq4", 0x3DF62ACF),
            ("fq4p5", 0x3DFCE181),
            ("fq5", 0x3D073D59),
            ("fq5p5", 0x3D1DDC2B),
            ("fq6", 0x3D116618),
        ];
        for (c, (name, bits)) in CODES.iter().zip(expected) {
            assert_eq!(c.name, name);
            assert_eq!(c.unit_bits(), bits, "{}", c.name);
        }
    }

    #[test]
    fn rates_match_code_names() {
        // bpw is encoded in the name: fq1 = 1.0, fq2p5 = 2.5, fq6 = 6.0.
        for c in &CODES {
            let rate: f32 = c
                .name
                .strip_prefix("fq")
                .unwrap()
                .replace('p', ".")
                .parse()
                .unwrap();
            assert_eq!(c.bpw(), rate, "{}", c.name);
        }
    }
}
