
/// Converts an IEEE-754 binary16 bit pattern to FP32 without external dependencies.
#[inline]
pub fn f16_to_f32(value: u16) -> f32 {
    let sign = ((value as u32) & 0x8000) << 16;
    let exponent = ((value >> 10) & 0x1f) as i32;
    let fraction = (value & 0x03ff) as u32;
    let bits = match exponent {
        0 if fraction == 0 => sign,
        0 => {
            let mut mantissa = fraction;
            let mut shift = 0u32;
            while (mantissa & 0x0400) == 0 { mantissa <<= 1; shift += 1; }
            let normalized = (mantissa & 0x03ff) << 13;
            sign | (((127 - 14 - shift as i32) as u32) << 23) | normalized
        }
        31 => sign | 0x7f80_0000 | (fraction << 13),
        _ => sign | (((exponent - 15 + 127) as u32) << 23) | (fraction << 13),
    };
    f32::from_bits(bits)
}

/// Converts IEEE-754 bfloat16 bit patterns to FP32 without changing their value.
#[inline]
pub fn bf16_to_f32(value: u16) -> f32 {
    f32::from_bits((value as u32) << 16)
}

/// Converts FP32 to bfloat16 using round-to-nearest, ties-to-even.
/// NaNs retain a nonzero BF16 payload so they cannot become infinity.
#[inline]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let exponent = bits & 0x7f80_0000;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0x7f80_0000 && mantissa != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    bits.wrapping_add(0x7fff + lsb).wrapping_shr(16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_ieee_half_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 5.9604645e-8);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn round_trips_exact_bf16_values() {
        for value in [0x0000u16, 0x8000, 0x3f80, 0xc020, 0x7f80, 0xff80] {
            assert_eq!(f32_to_bf16(bf16_to_f32(value)), value);
        }
    }

    #[test]
    fn rounds_halfway_values_to_even() {
        let even_midpoint = f32::from_bits(0x3f80_8000);
        let odd_midpoint = f32::from_bits(0x3f81_8000);
        assert_eq!(f32_to_bf16(even_midpoint), 0x3f80);
        assert_eq!(f32_to_bf16(odd_midpoint), 0x3f82);
    }

    #[test]
    fn nan_never_rounds_to_infinity() {
        let value = f32_to_bf16(f32::NAN);
        assert_eq!(value & 0x7f80, 0x7f80);
        assert_ne!(value & 0x007f, 0);
        assert!(bf16_to_f32(value).is_nan());
    }
}
