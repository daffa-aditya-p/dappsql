use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

// CRC32C (Castagnoli) polynomial in reflected form: 0x82F63B78.
// Matches x86 SSE4.2 hardware CRC32C instructions so hardware and software paths produce identical checksums.
const CRC32C_POLY: u32 = 0x82F6_3B78;

/// Precomputed slicing-by-8 tables for high-throughput software CRC32C (~1.5 GB/s fallback).
const fn build_crc32c_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (CRC32C_POLY & mask);
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut t = 1;
    while t < 8 {
        let mut j = 0;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            j += 1;
        }
        t += 1;
    }
    tables
}

static CRC32C_TABLES: [[u32; 256]; 8] = build_crc32c_tables();

/// Streaming CRC32C hasher supporting zero-copy scatter-gather checksums (e.g., skipping a page's checksum field).
#[derive(Debug, Clone, Copy)]
pub struct Crc32cHasher {
    state: u32,
}

impl Default for Crc32cHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32cHasher {
    #[inline]
    pub const fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    #[inline]
    pub fn update(&mut self, bytes: &[u8]) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("sse4.2") {
                // SAFETY: runtime-verified SSE4.2 availability.
                self.state = unsafe { crc32c_hw_x86_64(self.state, bytes) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("crc") {
                // SAFETY: runtime-verified ARMv8 CRC instruction availability.
                self.state = unsafe { crc32c_hw_aarch64(self.state, bytes) };
                return;
            }
        }
        self.state = crc32c_sw_slice8(self.state, bytes);
    }

    #[inline]
    pub const fn finalize(self) -> u32 {
        !self.state
    }
}

/// Compute CRC32C checksum over a byte slice using hardware acceleration (x86_64 SSE4.2 or
/// AArch64 ARMv8 CRC) when available, falling back to slicing-by-8 software lookup tables.
#[inline]
pub fn crc32c(bytes: &[u8]) -> u32 {
    let mut hasher = Crc32cHasher::new();
    hasher.update(bytes);
    hasher.finalize()
}

/// Returns true when hardware-accelerated CRC32C instructions are active on this CPU.
pub fn crc32c_hw_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("sse4.2")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("crc")
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// Human-readable name of the active CRC32C implementation on this CPU.
pub fn crc32c_backend_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sse4.2") {
            return "hardware (SSE4.2)";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            return "hardware (ARMv8 CRC)";
        }
    }
    "software (slicing-by-8)"
}

/// Backwards-compatible alias kept for callers expecting `crc32`.
#[inline]
pub fn crc32(bytes: &[u8]) -> u32 {
    crc32c(bytes)
}

#[inline]
fn crc32c_sw_slice8(mut crc: u32, mut bytes: &[u8]) -> u32 {
    while bytes.len() >= 8 {
        let lo = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) ^ crc;
        let hi = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        crc = CRC32C_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32C_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[4][((lo >> 24) & 0xFF) as usize]
            ^ CRC32C_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32C_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[0][((hi >> 24) & 0xFF) as usize];
        bytes = &bytes[8..];
    }
    for &b in bytes {
        crc = (crc >> 8) ^ CRC32C_TABLES[0][((crc ^ b as u32) & 0xFF) as usize];
    }
    crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_hw_x86_64(mut crc: u32, mut bytes: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};
    let mut crc64 = crc as u64;
    while bytes.len() >= 8 {
        let chunk = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        crc64 = _mm_crc32_u64(crc64, chunk);
        bytes = &bytes[8..];
    }
    crc = crc64 as u32;
    for &b in bytes {
        crc = _mm_crc32_u8(crc, b);
    }
    crc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_hw_aarch64(mut crc: u32, mut bytes: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd};
    while bytes.len() >= 8 {
        let chunk = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        crc = __crc32cd(crc, chunk);
        bytes = &bytes[8..];
    }
    for &b in bytes {
        crc = __crc32cb(crc, b);
    }
    crc
}

/// Fast non-cryptographic FxHash for internal hash joins, hash aggregates, buffer pool page table, and DISTINCT.
/// ~5-10x faster than SipHash for integer/short-key workloads.
#[derive(Default, Clone)]
pub struct FxHasher {
    hash: u64,
}

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl FxHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let v = u64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            self.mix(v);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let v = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            self.mix(v as u64);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let v = u16::from_ne_bytes([bytes[0], bytes[1]]);
            self.mix(v as u64);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.mix(b as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.mix(i as u64);
    }
}

pub type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub type FxHashSet<K> = HashSet<K, FxBuildHasher>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_and_sw_crc32c_match_standard_test_vector() {
        // RFC 3720 / iSCSI standard CRC32C check value for "123456789" is 0xE3069283.
        let sample = b"123456789";
        let sw = !crc32c_sw_slice8(0xFFFF_FFFF, sample);
        let auto = crc32c(sample);
        assert_eq!(sw, 0xE306_9283);
        assert_eq!(auto, 0xE306_9283);

        // Multi-chunk streaming equivalence on larger payload.
        let payload: Vec<u8> = (0..8192).map(|i| (i * 37 + 13) as u8).collect();
        let full = crc32c(&payload);
        let sw_full = !crc32c_sw_slice8(0xFFFF_FFFF, &payload);
        assert_eq!(full, sw_full);

        let mut streaming = Crc32cHasher::new();
        streaming.update(&payload[..28]);
        streaming.update(&payload[28..32]);
        streaming.update(&payload[32..]);
        assert_eq!(streaming.finalize(), full);
    }

    #[test]
    fn fx_hash_map_basic_ops() {
        let mut map: FxHashMap<u64, u64> = FxHashMap::default();
        for i in 0..1000 {
            map.insert(i, i * 2);
        }
        for i in 0..1000 {
            assert_eq!(map.get(&i), Some(&(i * 2)));
        }
    }
}
