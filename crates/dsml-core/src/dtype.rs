//! Data types and reduced-precision conversions (FP16 / BF16).

/// Supported element types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I8,
    U8,
    Bool,
}

impl DType {
    pub fn size_bytes(self) -> usize {
        match self {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I8 | DType::U8 | DType::Bool => 1,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            DType::F64 => "float64",
            DType::F32 => "float32",
            DType::F16 => "float16",
            DType::BF16 => "bfloat16",
            DType::I64 => "int64",
            DType::I32 => "int32",
            DType::I8 => "int8",
            DType::U8 => "uint8",
            DType::Bool => "bool",
        }
    }
    pub fn parse(s: &str) -> Option<DType> {
        Some(match s {
            "float64" | "f64" | "F64" => DType::F64,
            "float32" | "f32" | "F32" => DType::F32,
            "float16" | "f16" | "F16" => DType::F16,
            "bfloat16" | "bf16" | "BF16" => DType::BF16,
            "int64" | "i64" | "I64" => DType::I64,
            "int32" | "i32" | "I32" => DType::I32,
            "int8" | "i8" | "I8" => DType::I8,
            "uint8" | "u8" | "U8" => DType::U8,
            "bool" | "BOOL" => DType::Bool,
            _ => return None,
        })
    }
}

/// f32 → IEEE-754 half precision bits (round to nearest even).
pub fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mut mant = x & 0x007f_ffff;
    if exp == 0xff {
        // inf / nan
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00; // overflow → inf
    }
    if e <= 0 {
        if e < -10 {
            return sign; // underflow → 0
        }
        mant |= 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rounded = mant + half - 1 + ((mant >> shift) & 1);
        return sign | (rounded >> shift) as u16;
    }
    let rounded = mant + 0x0fff + ((mant >> 13) & 1);
    if rounded & 0x0080_0000 != 0 {
        let e2 = e + 1;
        if e2 >= 0x1f {
            return sign | 0x7c00;
        }
        return sign | ((e2 as u16) << 10);
    }
    sign | ((e as u16) << 10) | (rounded >> 13) as u16
}

/// IEEE-754 half bits → f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // subnormal
            let mut e = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// f32 → bfloat16 bits (round to nearest even).
pub fn f32_to_bf16(v: f32) -> u16 {
    let x = v.to_bits();
    if v.is_nan() {
        return ((x >> 16) | 0x40) as u16;
    }
    let rounding = 0x7fff + ((x >> 16) & 1);
    ((x + rounding) >> 16) as u16
}

/// bfloat16 bits → f32.
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn half_roundtrip() {
        for v in [0.0f32, 1.0, -2.5, 0.1, 65504.0, 1e-5, 1.234567] {
            let r = f16_to_f32(f32_to_f16(v));
            assert!((r - v).abs() <= v.abs() * 1e-3 + 1e-6, "{v} -> {r}");
            let b = bf16_to_f32(f32_to_bf16(v));
            assert!((b - v).abs() <= v.abs() * 1e-2 + 1e-6, "{v} -> {b}");
        }
        assert!(f16_to_f32(f32_to_f16(1e6)).is_infinite());
        assert_eq!(DType::parse("float32"), Some(DType::F32));
    }
}
