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
