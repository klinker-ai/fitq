//! Safetensors dtypes and the `exact` kind conversion to FP32 (spec §1.3).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    Bf16,
    F32,
    F64,
    F8E4M3,
    F8E5M2,
    F8E8M0,
}

impl DType {
    pub fn itemsize(self) -> usize {
        match self {
            DType::Bool | DType::U8 | DType::I8 | DType::F8E4M3 | DType::F8E5M2 | DType::F8E8M0 => {
                1
            }
            DType::U16 | DType::I16 | DType::F16 | DType::Bf16 => 2,
            DType::U32 | DType::I32 | DType::F32 => 4,
            DType::U64 | DType::I64 | DType::F64 => 8,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::Bool => "BOOL",
            DType::U8 => "U8",
            DType::I8 => "I8",
            DType::U16 => "U16",
            DType::I16 => "I16",
            DType::U32 => "U32",
            DType::I32 => "I32",
            DType::U64 => "U64",
            DType::I64 => "I64",
            DType::F16 => "F16",
            DType::Bf16 => "BF16",
            DType::F32 => "F32",
            DType::F64 => "F64",
            DType::F8E4M3 => "F8_E4M3",
            DType::F8E5M2 => "F8_E5M2",
            DType::F8E8M0 => "F8_E8M0",
        }
    }
}

impl std::str::FromStr for DType {
    type Err = String;
    fn from_str(s: &str) -> Result<DType, String> {
        Ok(match s {
            "BOOL" => DType::Bool,
            "U8" => DType::U8,
            "I8" => DType::I8,
            "U16" => DType::U16,
            "I16" => DType::I16,
            "U32" => DType::U32,
            "I32" => DType::I32,
            "U64" => DType::U64,
            "I64" => DType::I64,
            "F16" => DType::F16,
            "BF16" => DType::Bf16,
            "F32" => DType::F32,
            "F64" => DType::F64,
            "F8_E4M3" => DType::F8E4M3,
            "F8_E5M2" => DType::F8E5M2,
            "F8_E8M0" => DType::F8E8M0,
            other => return Err(format!("unknown safetensors dtype {other}")),
        })
    }
}

/// One FP8 value to FP32 (reader2 `_f8_table`, exact in FP32).
fn f8_to_f32(v: u8, ebits: u32, mbits: u32, bias: i32, e4m3: bool) -> f32 {
    let s = if v & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((v >> mbits) & ((1 << ebits) - 1)) as i32;
    let m = (v & ((1 << mbits) - 1)) as i32;
    if e4m3 && e == 15 && m == 7 {
        f32::NAN
    } else if !e4m3 && e == 31 {
        if m == 0 { s * f32::INFINITY } else { f32::NAN }
    } else if e == 0 {
        s * m as f32 * 2f32.powi(1 - bias - mbits as i32)
    } else {
        s * (1.0 + m as f32 / (1u32 << mbits) as f32) * 2f32.powi(e - bias)
    }
}

/// One E8M0 value to FP32 (spec §1.3.1): byte `b` means `2^(b-127)`;
/// 255 is NaN (refused as a block scale by the container rules).
pub fn f8e8m0_to_f32(b: u8) -> f32 {
    if b == 255 {
        f32::NAN
    } else {
        (2f64.powi(b as i32 - 127)) as f32
    }
}

/// E2M1 nibble values for FP4 elements: low three bits magnitude, high bit
/// sign (index 8 is negative zero).
pub const FP4_E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Raw little-endian `exact` tensor bytes to FP32 values.
pub fn exact_to_f32(dtype: DType, raw: &[u8]) -> Result<Vec<f32>, String> {
    let n = raw.len() / dtype.itemsize();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let b = &raw[i * dtype.itemsize()..(i + 1) * dtype.itemsize()];
        let v = match dtype {
            DType::Bool => {
                if b[0] > 1 {
                    return Err("BOOL byte other than 0 or 1".to_string());
                }
                b[0] as f32
            }
            DType::U8 => b[0] as f32,
            DType::I8 => (b[0] as i8) as f32,
            DType::U16 => u16::from_le_bytes(b.try_into().unwrap()) as f32,
            DType::I16 => i16::from_le_bytes(b.try_into().unwrap()) as f32,
            DType::U32 => u32::from_le_bytes(b.try_into().unwrap()) as f32,
            DType::I32 => i32::from_le_bytes(b.try_into().unwrap()) as f32,
            DType::U64 => u64::from_le_bytes(b.try_into().unwrap()) as f32,
            DType::I64 => i64::from_le_bytes(b.try_into().unwrap()) as f32,
            DType::F16 => half::f16::from_le_bytes(b.try_into().unwrap()).to_f32(),
            DType::Bf16 => half::bf16::from_le_bytes(b.try_into().unwrap()).to_f32(),
            DType::F32 => f32::from_le_bytes(b.try_into().unwrap()),
            DType::F64 => f64::from_le_bytes(b.try_into().unwrap()) as f32,
            DType::F8E4M3 => f8_to_f32(b[0], 4, 3, 7, true),
            DType::F8E5M2 => f8_to_f32(b[0], 5, 2, 15, false),
            DType::F8E8M0 => f8e8m0_to_f32(b[0]),
        };
        out.push(v);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f8_special_values() {
        // E4M3: 0x80 = -0, 0x7F = NaN, 0x38 = 1.0 (e=7, m=0, bias 7).
        assert_eq!(f8_to_f32(0x38, 4, 3, 7, true), 1.0);
        assert!(f8_to_f32(0x7F, 4, 3, 7, true).is_nan());
        assert_eq!(f8_to_f32(0x80, 4, 3, 7, true), -0.0);
        // E5M2: 0x3C = 1.0 (e=15, m=0, bias 15); 0x7C = inf; 0x7E = NaN.
        assert_eq!(f8_to_f32(0x3C, 5, 2, 15, false), 1.0);
        assert_eq!(f8_to_f32(0x7C, 5, 2, 15, false), f32::INFINITY);
        assert!(f8_to_f32(0x7E, 5, 2, 15, false).is_nan());
        // Subnormal E4M3: 0x01 = 2^-9.
        assert_eq!(f8_to_f32(0x01, 4, 3, 7, true), 2f32.powi(-9));
    }

    #[test]
    fn f8e8m0_values() {
        assert_eq!(f8e8m0_to_f32(127), 1.0);
        assert_eq!(f8e8m0_to_f32(128), 2.0);
        assert_eq!(f8e8m0_to_f32(126), 0.5);
        assert_eq!(f8e8m0_to_f32(254), 2f32.powi(127));
        assert_eq!(
            f8e8m0_to_f32(0).to_bits(),
            (2f64.powi(-127) as f32).to_bits()
        );
        assert!(f8e8m0_to_f32(255).is_nan());
    }

    #[test]
    fn e2m1_nibbles() {
        assert_eq!(FP4_E2M1[0], 0.0);
        assert_eq!(FP4_E2M1[7], 6.0);
        assert_eq!(FP4_E2M1[15], -6.0);
        assert!(FP4_E2M1[8].is_sign_negative() && FP4_E2M1[8] == 0.0);
    }

    #[test]
    fn exact_bool_refused() {
        assert!(exact_to_f32(DType::Bool, &[2]).is_err());
        assert_eq!(exact_to_f32(DType::Bool, &[1]).unwrap(), vec![1.0]);
    }
}
