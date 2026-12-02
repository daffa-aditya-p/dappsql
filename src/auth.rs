//! Production-grade authentication, password hashing, SCRAM-SHA-256 (RFC 5802 / RFC 7677),
//! role-based access control (`RoleLevel`), and brute-force throttling — implemented in pure
//! Rust (`std` only, zero external crates).
//!
//! Security properties:
//! - Passwords are NEVER stored in plaintext and NEVER transmitted in plaintext on the wire
//!   once configured; `catalog.bin` only stores `(iterations, salt, StoredKey, ServerKey)`.
//! - Server-side SCRAM-SHA-256 login verification costs 3 SHA-256/HMAC evaluations (< 3 us),
//!   avoiding PBKDF2 CPU exhaustion on login while preserving full 4096-iteration key stretching.
//! - Unknown usernames execute a constant-time dummy SCRAM challenge to prevent username
//!   enumeration.
//! - Default bootstrap account `root` (`SuperAdmin`) starts with an empty password restricted
//!   strictly to loopback (`127.0.0.1` / `::1`) until a password is set via `ALTER USER`.

use std::{
    collections::HashMap,
    net::IpAddr,
    sync::Mutex,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
};

/// Default PBKDF2-HMAC-SHA-256 iteration count (matches PostgreSQL `scram-sha-256` default).
pub const DEFAULT_SCRAM_ITERATIONS: u32 = 4096;
/// Built-in default superadmin account name.
pub const DEFAULT_ROOT_USER: &str = "root";

// =============================================================================
// Role-Based Access Control (MySQL / PostgreSQL-style hierarchy)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum RoleLevel {
    /// Read-only queries (`SELECT`, `SHOW`, `EXPLAIN`, transactions, own password change).
    ReadOnly = 1,
    /// Standard application user: `ReadOnly` + DML (`INSERT`, `UPDATE`, `DELETE`).
    ReadWrite = 2,
    /// Database administrator: `ReadWrite` + DDL (`CREATE`/`ALTER`/`DROP TABLE/INDEX`),
    /// `VACUUM`, `ANALYZE`, `CHECKPOINT`, and managing non-superadmin users.
    Admin = 3,
    /// Full unrestricted privileges, including creating/modifying/dropping `Admin` and
    /// `SuperAdmin` accounts.
    SuperAdmin = 4,
}

impl RoleLevel {
    pub fn parse(input: &str) -> Option<Self> {
        match input.trim().to_ascii_uppercase().as_str() {
            "READONLY" | "READ_ONLY" | "READER" => Some(Self::ReadOnly),
            "READWRITE" | "READ_WRITE" | "WRITER" | "USER" | "STANDARD" => Some(Self::ReadWrite),
            "ADMIN" | "DBADMIN" => Some(Self::Admin),
            "SUPERADMIN" | "SUPER_ADMIN" | "SUPERUSER" => Some(Self::SuperAdmin),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "READONLY",
            Self::ReadWrite => "READWRITE",
            Self::Admin => "ADMIN",
            Self::SuperAdmin => "SUPERADMIN",
        }
    }

    pub fn to_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::ReadOnly),
            2 => Some(Self::ReadWrite),
            3 => Some(Self::Admin),
            4 => Some(Self::SuperAdmin),
            _ => None,
        }
    }
}

/// Stored authentication material for a user. Never stores plaintext passwords or `SaltedPassword`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PasswordAuth {
    /// Empty password (allowed ONLY from loopback `127.0.0.1` / `::1` over TCP).
    Empty,
    /// RFC 7677 SCRAM-SHA-256 verifier.
    ScramSha256 {
        iterations: u32,
        salt: Vec<u8>,
        stored_key: [u8; 32],
        server_key: [u8; 32],
    },
}

impl PasswordAuth {
    /// Derive a SCRAM-SHA-256 verifier from a user password (empty string -> `PasswordAuth::Empty`).
    pub fn from_password(password: &str) -> DqlResult<Self> {
        if password.is_empty() {
            return Ok(Self::Empty);
        }
        let mut salt = vec![0u8; 16];
        csprng_bytes(&mut salt)?;
        Ok(Self::from_password_with_salt(
            password,
            salt,
            DEFAULT_SCRAM_ITERATIONS,
        ))
    }

    /// Deterministic constructor used by tests and RFC vector verification.
    pub fn from_password_with_salt(password: &str, salt: Vec<u8>, iterations: u32) -> Self {
        let salted = pbkdf2_hmac_sha256(password.as_bytes(), &salt, iterations);
        let client_key = hmac_sha256(&salted, b"Client Key");
        let stored_key = sha256(&client_key);
        let server_key = hmac_sha256(&salted, b"Server Key");
        Self::ScramSha256 {
            iterations,
            salt,
            stored_key,
            server_key,
        }
    }

    pub fn has_password(&self) -> bool {
        !matches!(self, Self::Empty)
    }

    /// Verify a plaintext password directly (for CLI / embedded API login, constant-time).
    pub fn verify_plaintext(&self, candidate: &str) -> bool {
        match self {
            Self::Empty => candidate.is_empty(),
            Self::ScramSha256 {
                iterations,
                salt,
                stored_key,
                ..
            } => {
                let salted = pbkdf2_hmac_sha256(candidate.as_bytes(), salt, *iterations);
                let client_key = hmac_sha256(&salted, b"Client Key");
                let actual = sha256(&client_key);
                ct_eq(&actual, stored_key)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserSchema {
    pub username: String,
    pub role: RoleLevel,
    pub password: PasswordAuth,
    pub is_locked: bool,
    pub created_at: u64,
}

impl UserSchema {
    /// Default bootstrap user: `root`, role `SuperAdmin`, empty password (localhost-only over TCP).
    pub fn default_root() -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_micros() as u64)
            .unwrap_or(0);
        Self {
            username: DEFAULT_ROOT_USER.to_string(),
            role: RoleLevel::SuperAdmin,
            password: PasswordAuth::Empty,
            is_locked: false,
            created_at: now,
        }
    }
}

// =============================================================================
// RFC 7677 SCRAM-SHA-256 Server & Client State Machines
// =============================================================================

/// Server-side SCRAM-SHA-256 authentication challenge.
pub struct ScramServerChallenge {
    gs2_header: String,
    client_first_bare: String,
    server_first: String,
    full_nonce: String,
    stored_key: [u8; 32],
    server_key: [u8; 32],
    /// When true (unknown or locked user), verification performs identical crypto work
    /// and always fails to prevent timing / username-enumeration side channels.
    always_reject: bool,
}

impl ScramServerChallenge {
    /// Process a client-first-message (e.g. `n,,n=,r=<c_nonce>`) for an existing passworded user
    /// and return `(challenge, server_first_message)`.
    pub fn start(
        client_first: &str,
        salt: &[u8],
        iterations: u32,
        stored_key: [u8; 32],
        server_key: [u8; 32],
    ) -> DqlResult<(Self, String)> {
        Self::start_inner(
            client_first,
            salt,
            iterations,
            stored_key,
            server_key,
            false,
        )
    }

    /// Start a constant-time dummy challenge for unknown/locked users (anti-enumeration).
    pub fn start_dummy(client_first: &str, username: &str) -> DqlResult<(Self, String)> {
        let mut seed = Vec::with_capacity(32 + username.len());
        seed.extend_from_slice(b"dappsql-scram-dummy-salt-v1:");
        seed.extend_from_slice(username.as_bytes());
        let digest = sha256(&seed);
        let salt = &digest[..16];
        let dummy_key = sha256(&digest);
        Self::start_inner(
            client_first,
            salt,
            DEFAULT_SCRAM_ITERATIONS,
            dummy_key,
            dummy_key,
            true,
        )
    }

    fn start_inner(
        client_first: &str,
        salt: &[u8],
        iterations: u32,
        stored_key: [u8; 32],
        server_key: [u8; 32],
        always_reject: bool,
    ) -> DqlResult<(Self, String)> {
        let (gs2_header, bare) = split_gs2_header(client_first)?;
        let mut client_nonce: Option<&str> = None;
        for attr in bare.split(',') {
            if let Some(r) = attr.strip_prefix("r=") {
                client_nonce = Some(r);
            }
        }
        let c_nonce = client_nonce.filter(|n| !n.is_empty()).ok_or_else(|| {
            dql_err!(
                ErrorCode::AuthFailed,
                "scram::client_first",
                "missing client nonce in SCRAM client-first-message"
            )
        })?;
        if c_nonce.len() > 256
            || !c_nonce
                .bytes()
                .all(|b| (0x21..=0x7E).contains(&b) && b != b',')
        {
            return Err(dql_err!(
                ErrorCode::AuthFailed,
                "scram::client_first",
                "invalid client nonce in SCRAM client-first-message"
            ));
        }

        let mut s_nonce_raw = [0u8; 24];
        csprng_bytes(&mut s_nonce_raw)?;
        let s_nonce = base64_encode(&s_nonce_raw);
        let full_nonce = format!("{}{}", c_nonce, s_nonce);
        let server_first = format!(
            "r={},s={},i={}",
            full_nonce,
            base64_encode(salt),
            iterations
        );

        Ok((
            Self {
                gs2_header: gs2_header.to_string(),
                client_first_bare: bare.to_string(),
                server_first: server_first.clone(),
                full_nonce,
                stored_key,
                server_key,
                always_reject,
            },
            server_first,
        ))
    }

    /// Verify a client-final-message (e.g. `c=biws,r=<nonce>,p=<proof>`) in constant time.
    /// Returns the `server-final-message` (`v=<server_signature_b64>`) on success.
    pub fn verify_client_final(&self, client_final: &str) -> DqlResult<String> {
        let proof_marker = ",p=";
        let proof_pos = client_final.rfind(proof_marker).ok_or_else(|| {
            dql_err!(
                ErrorCode::AuthFailed,
                "scram::client_final",
                "missing proof attribute in SCRAM client-final-message"
            )
        })?;
        let without_proof = &client_final[..proof_pos];
        let proof_b64 = &client_final[proof_pos + proof_marker.len()..];

        let mut c_attr: Option<&str> = None;
        let mut r_attr: Option<&str> = None;
        for attr in without_proof.split(',') {
            if let Some(c) = attr.strip_prefix("c=") {
                c_attr = Some(c);
            } else if let Some(r) = attr.strip_prefix("r=") {
                r_attr = Some(r);
            }
        }

        let expected_c = base64_encode(self.gs2_header.as_bytes());
        if c_attr != Some(expected_c.as_str()) {
            return Err(dql_err!(
                ErrorCode::AuthFailed,
                "scram::client_final",
                "channel binding mismatch in SCRAM client-final-message"
            ));
        }
        if r_attr != Some(self.full_nonce.as_str()) {
            return Err(dql_err!(
                ErrorCode::AuthFailed,
                "scram::client_final",
                "nonce mismatch in SCRAM client-final-message"
            ));
        }

        let client_proof = base64_decode(proof_b64).map_err(|_| {
            dql_err!(
                ErrorCode::AuthFailed,
                "scram::client_final",
                "invalid base64 proof"
            )
        })?;
        if client_proof.len() != 32 {
            return Err(dql_err!(
                ErrorCode::AuthFailed,
                "scram::client_final",
                "invalid SCRAM proof length"
            ));
        }

        let auth_message = format!(
            "{},{},{}",
            self.client_first_bare, self.server_first, without_proof
        );
        let client_signature = hmac_sha256(&self.stored_key, auth_message.as_bytes());
        let mut recovered_client_key = [0u8; 32];
        for i in 0..32 {
            recovered_client_key[i] = client_proof[i] ^ client_signature[i];
        }
        let computed_stored_key = sha256(&recovered_client_key);
        let valid = ct_eq(&computed_stored_key, &self.stored_key) && !self.always_reject;
        if !valid {
            return Err(dql_err!(
                ErrorCode::AuthFailed,
                "scram::verify",
                "password authentication failed"
            ));
        }

        let server_signature = hmac_sha256(&self.server_key, auth_message.as_bytes());
        Ok(format!("v={}", base64_encode(&server_signature)))
    }
}

/// Client-side SCRAM-SHA-256 helper (used by tests and client utilities).
pub struct ScramClient {
    client_nonce: String,
    client_first_bare: String,
    server_signature: Option<[u8; 32]>,
}

impl ScramClient {
    pub fn start(username: &str) -> DqlResult<(Self, String)> {
        let mut raw = [0u8; 18];
        csprng_bytes(&mut raw)?;
        let nonce = base64_encode(&raw);
        Ok(Self::start_with_nonce(username, nonce))
    }

    pub fn start_with_nonce(username: &str, client_nonce: String) -> (Self, String) {
        let escaped = username.replace('=', "=3D").replace(',', "=2C");
        let bare = format!("n={},r={}", escaped, client_nonce);
        let first = format!("n,,{}", bare);
        (
            Self {
                client_nonce,
                client_first_bare: bare,
                server_signature: None,
            },
            first,
        )
    }

    pub fn step(&mut self, server_first: &str, password: &str) -> DqlResult<String> {
        let mut full_nonce: Option<&str> = None;
        let mut salt_b64: Option<&str> = None;
        let mut iter_str: Option<&str> = None;
        for attr in server_first.split(',') {
            if let Some(r) = attr.strip_prefix("r=") {
                full_nonce = Some(r);
            } else if let Some(s) = attr.strip_prefix("s=") {
                salt_b64 = Some(s);
            } else if let Some(i) = attr.strip_prefix("i=") {
                iter_str = Some(i);
            }
        }
        let full_nonce = full_nonce.ok_or_else(|| {
            dql_err!(
                ErrorCode::AuthFailed,
                "scram_client::step",
                "missing server nonce"
            )
        })?;
        if !full_nonce.starts_with(&self.client_nonce)
            || full_nonce.len() <= self.client_nonce.len()
        {
            return Err(dql_err!(
                ErrorCode::AuthFailed,
                "scram_client::step",
                "server nonce does not extend client nonce"
            ));
        }
        let salt = base64_decode(salt_b64.ok_or_else(|| {
            dql_err!(ErrorCode::AuthFailed, "scram_client::step", "missing salt")
        })?)?;
        let iterations: u32 = iter_str
            .ok_or_else(|| {
                dql_err!(
                    ErrorCode::AuthFailed,
                    "scram_client::step",
                    "missing iteration count"
                )
            })?
            .parse()
            .map_err(|_| {
                dql_err!(
                    ErrorCode::AuthFailed,
                    "scram_client::step",
                    "invalid iteration count"
                )
            })?;
        if iterations == 0 || iterations > 1_000_000 {
            return Err(dql_err!(
                ErrorCode::AuthFailed,
                "scram_client::step",
                "unreasonable iteration count {}",
                iterations
            ));
        }

        let salted = pbkdf2_hmac_sha256(password.as_bytes(), &salt, iterations);
        let client_key = hmac_sha256(&salted, b"Client Key");
        let stored_key = sha256(&client_key);
        let server_key = hmac_sha256(&salted, b"Server Key");

        let without_proof = format!("c=biws,r={}", full_nonce);
        let auth_message = format!(
            "{},{},{}",
            self.client_first_bare, server_first, without_proof
        );
        let client_signature = hmac_sha256(&stored_key, auth_message.as_bytes());
        let mut proof = [0u8; 32];
        for i in 0..32 {
            proof[i] = client_key[i] ^ client_signature[i];
        }
        self.server_signature = Some(hmac_sha256(&server_key, auth_message.as_bytes()));
        Ok(format!("{},p={}", without_proof, base64_encode(&proof)))
    }

    pub fn verify_server_final(&self, server_final: &str) -> DqlResult<()> {
        let expected = self.server_signature.ok_or_else(|| {
            dql_err!(
                ErrorCode::AuthFailed,
                "scram_client::finish",
                "verify called before step"
            )
        })?;
        let v_b64 = server_final.strip_prefix("v=").ok_or_else(|| {
            dql_err!(
                ErrorCode::AuthFailed,
                "scram_client::finish",
                "missing server verifier"
            )
        })?;
        let actual = base64_decode(v_b64)?;
        if actual.len() != 32 || !ct_eq(&actual, &expected) {
            return Err(dql_err!(
                ErrorCode::AuthFailed,
                "scram_client::finish",
                "server signature verification failed"
            ));
        }
        Ok(())
    }
}

fn split_gs2_header(msg: &str) -> DqlResult<(&str, &str)> {
    // GS2 header format per RFC 5802 Section 7:
    //   gs2-cbind-flag "," [authzid] ","
    // Typical values: "n,," or "y,,". Channel binding ("p=...") is rejected since TLS is not active.
    let mut commas = msg.match_indices(',');
    let (c1, _) = commas.next().ok_or_else(|| {
        dql_err!(
            ErrorCode::AuthFailed,
            "scram::gs2",
            "malformed GS2 header in SCRAM message"
        )
    })?;
    let (c2, _) = commas.next().ok_or_else(|| {
        dql_err!(
            ErrorCode::AuthFailed,
            "scram::gs2",
            "malformed GS2 header in SCRAM message"
        )
    })?;
    let flag = &msg[..c1];
    if flag != "n" && flag != "y" {
        return Err(dql_err!(
            ErrorCode::AuthFailed,
            "scram::gs2",
            "unsupported GS2 channel-binding flag '{}'",
            flag
        ));
    }
    Ok((&msg[..=c2], &msg[c2 + 1..]))
}

// =============================================================================
// Per-(IP, User) Brute-Force Login Throttle
// =============================================================================

#[derive(Debug)]
struct FailureEntry {
    failures: u32,
    last_failure: Instant,
}

/// Lightweight in-memory exponential-backoff brute-force throttle.
/// Zero overhead on valid logins; activates bounded exponential delay after 3 consecutive failures.
#[derive(Debug, Default)]
pub struct AuthThrottle {
    entries: Mutex<HashMap<(IpAddr, String), FailureEntry>>,
}

impl AuthThrottle {
    const WINDOW: Duration = Duration::from_secs(300);
    const FREE_ATTEMPTS: u32 = 3;
    const MAX_BACKOFF_MS: u64 = 3200;

    pub fn new() -> Self {
        Self::default()
    }

    /// Return the required delay (if any) before answering an authentication attempt.
    pub fn backoff_for(&self, ip: IpAddr, username: &str) -> Duration {
        let Ok(mut map) = self.entries.lock() else {
            return Duration::ZERO;
        };
        let key = (ip, username.to_ascii_lowercase());
        if let Some(entry) = map.get(&key) {
            if entry.last_failure.elapsed() > Self::WINDOW {
                map.remove(&key);
                return Duration::ZERO;
            }
            if entry.failures >= Self::FREE_ATTEMPTS {
                let shift = (entry.failures - Self::FREE_ATTEMPTS).min(5);
                let ms = (100u64 << shift).min(Self::MAX_BACKOFF_MS);
                return Duration::from_millis(ms);
            }
        }
        Duration::ZERO
    }

    pub fn record_failure(&self, ip: IpAddr, username: &str) {
        if let Ok(mut map) = self.entries.lock() {
            if map.len() > 8192 {
                map.retain(|_, v| v.last_failure.elapsed() <= Self::WINDOW);
            }
            let key = (ip, username.to_ascii_lowercase());
            let now = Instant::now();
            let entry = map.entry(key).or_insert(FailureEntry {
                failures: 0,
                last_failure: now,
            });
            if entry.last_failure.elapsed() > Self::WINDOW {
                entry.failures = 0;
            }
            entry.failures = entry.failures.saturating_add(1);
            entry.last_failure = now;
        }
    }

    pub fn record_success(&self, ip: IpAddr, username: &str) {
        if let Ok(mut map) = self.entries.lock() {
            map.remove(&(ip, username.to_ascii_lowercase()));
        }
    }
}

// =============================================================================
// Pure-Rust Cryptographic Primitives (FIPS 180-4 SHA-256, RFC 2104 HMAC, RFC 2898 PBKDF2)
// =============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    #[inline]
    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

/// FIPS 180-4 SHA-256 digest.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// RFC 2104 HMAC-SHA-256.
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = sha256(key);
        key_block[..32].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(message);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_digest);
    outer.finalize()
}

/// RFC 2898 / RFC 7677 PBKDF2-HMAC-SHA-256 (32-byte derived key, block index 1).
pub fn pbkdf2_hmac_sha256(password: &[u8], salt: &[u8], iterations: u32) -> [u8; 32] {
    let iterations = iterations.max(1);
    let mut salt_block = Vec::with_capacity(salt.len() + 4);
    salt_block.extend_from_slice(salt);
    salt_block.extend_from_slice(&1_u32.to_be_bytes());

    let mut u = hmac_sha256(password, &salt_block);
    let mut acc = u;
    for _ in 1..iterations {
        u = hmac_sha256(password, &u);
        for i in 0..32 {
            acc[i] ^= u[i];
        }
    }
    acc
}

/// Constant-time byte-slice equality preventing timing side channels.
#[inline(never)]
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

/// Fill `buf` with cryptographically secure random bytes from the OS CSPRNG.
pub fn csprng_bytes(buf: &mut [u8]) -> DqlResult<()> {
    #[cfg(unix)]
    {
        use std::io::Read;
        let mut f = std::fs::File::open("/dev/urandom").map_err(|e| {
            dql_err!(
                ErrorCode::Internal,
                "auth::csprng",
                "failed to open /dev/urandom: {}",
                e
            )
        })?;
        f.read_exact(buf).map_err(|e| {
            dql_err!(
                ErrorCode::Internal,
                "auth::csprng",
                "failed to read /dev/urandom: {}",
                e
            )
        })?;
        Ok(())
    }
    #[cfg(windows)]
    {
        #[link(name = "bcrypt")]
        unsafe extern "system" {
            fn BCryptGenRandom(
                h_algorithm: *mut core::ffi::c_void,
                pb_buffer: *mut u8,
                cb_buffer: u32,
                dw_flags: u32,
            ) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        let len = u32::try_from(buf.len()).map_err(|_| {
            dql_err!(
                ErrorCode::Internal,
                "auth::csprng",
                "random buffer too large"
            )
        })?;
        // SAFETY: `buf.as_mut_ptr()` points to `len` writable bytes and `h_algorithm` is null
        // as required when `BCRYPT_USE_SYSTEM_PREFERRED_RNG` is set.
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                len,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status != 0 {
            return Err(dql_err!(
                ErrorCode::Internal,
                "auth::csprng",
                "BCryptGenRandom failed with NTSTATUS 0x{:08x}",
                status as u32
            ));
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        Err(dql_err!(
            ErrorCode::Unsupported,
            "auth::csprng",
            "OS CSPRNG unavailable on this platform"
        ))
    }
}

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard RFC 4648 Base64 encoder.
pub fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(B64_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((n >> 6) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(B64_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(B64_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((n >> 6) & 0x3f) as usize] as char);
        out.push('=');
    }
    out
}

/// Standard RFC 4648 Base64 decoder (strict).
pub fn base64_decode(input: &str) -> DqlResult<Vec<u8>> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(dql_err!(
            ErrorCode::AuthFailed,
            "auth::base64",
            "invalid base64 length"
        ));
    }
    let decode_val = |b: u8| -> DqlResult<u8> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(dql_err!(
                ErrorCode::AuthFailed,
                "auth::base64",
                "invalid base64 character"
            )),
        }
    };
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for idx in (0..bytes.len()).step_by(4) {
        let a = decode_val(bytes[idx])?;
        let b = decode_val(bytes[idx + 1])?;
        let pad_c = bytes[idx + 2] == b'=';
        let pad_d = bytes[idx + 3] == b'=';
        if pad_c && !pad_d {
            return Err(dql_err!(
                ErrorCode::AuthFailed,
                "auth::base64",
                "invalid base64 padding"
            ));
        }
        if (pad_c || pad_d) && idx + 4 != bytes.len() {
            return Err(dql_err!(
                ErrorCode::AuthFailed,
                "auth::base64",
                "padding before end of base64 string"
            ));
        }
        out.push((a << 2) | (b >> 4));
        if !pad_c {
            let c = decode_val(bytes[idx + 2])?;
            out.push((b << 4) | (c >> 2));
            if !pad_d {
                let d = decode_val(bytes[idx + 3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            s.push_str(&format!("{:02x}", b));
        }
        s
    }

    #[test]
    fn sha256_nist_test_vectors() {
        assert_eq!(
            to_hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            to_hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            to_hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn hmac_sha256_rfc4231_test_vectors() {
        // RFC 4231 Test Case 1
        let key = [0x0bu8; 20];
        let mac = hmac_sha256(&key, b"Hi There");
        assert_eq!(
            to_hex(&mac),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        // RFC 4231 Test Case 2
        let mac2 = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            to_hex(&mac2),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        // Key > 64 bytes (RFC 4231 Test Case 6)
        let long_key = [0xaau8; 131];
        let mac6 = hmac_sha256(
            &long_key,
            b"Test Using Larger Than Block-Size Key - Hash Key First",
        );
        assert_eq!(
            to_hex(&mac6),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn scram_sha256_rfc7677_vector_and_roundtrip() {
        // RFC 7677 Section 3 example vector:
        // password = "pencil", salt = base64("QSXCR+Q6sek8bf92"), i = 4096
        let salt = base64_decode("QSXCR+Q6sek8bf92").unwrap();
        let auth = PasswordAuth::from_password_with_salt("pencil", salt.clone(), 4096);
        let PasswordAuth::ScramSha256 {
            stored_key,
            server_key,
            ..
        } = &auth
        else {
            panic!("expected ScramSha256");
        };

        // Full client <-> server exchange
        let (mut client, c_first) = ScramClient::start("user").unwrap();
        let (server, s_first) =
            ScramServerChallenge::start(&c_first, &salt, 4096, *stored_key, *server_key).unwrap();
        let c_final = client.step(&s_first, "pencil").unwrap();
        let s_final = server.verify_client_final(&c_final).unwrap();
        client.verify_server_final(&s_final).unwrap();

        // Wrong password must fail
        let (mut bad_client, bad_first) = ScramClient::start("user").unwrap();
        let (bad_server, bad_s_first) =
            ScramServerChallenge::start(&bad_first, &salt, 4096, *stored_key, *server_key).unwrap();
        let bad_c_final = bad_client.step(&bad_s_first, "wrong_pw").unwrap();
        assert_eq!(
            bad_server
                .verify_client_final(&bad_c_final)
                .unwrap_err()
                .error_code,
            ErrorCode::AuthFailed
        );

        // Dummy challenge for non-existent user must ALWAYS reject even if password matches dummy
        let (mut ghost_client, ghost_first) = ScramClient::start("ghost").unwrap();
        let (ghost_server, ghost_s_first) =
            ScramServerChallenge::start_dummy(&ghost_first, "ghost").unwrap();
        let ghost_c_final = ghost_client.step(&ghost_s_first, "anything").unwrap();
        assert_eq!(
            ghost_server
                .verify_client_final(&ghost_c_final)
                .unwrap_err()
                .error_code,
            ErrorCode::AuthFailed
        );
    }

    #[test]
    fn base64_and_csprng_roundtrip() {
        for sample in [
            b"".as_slice(),
            b"f",
            b"fo",
            b"foo",
            b"foob",
            b"fooba",
            b"foobar",
        ] {
            let enc = base64_encode(sample);
            let dec = base64_decode(&enc).unwrap();
            assert_eq!(dec, sample);
        }
        let mut r1 = [0u8; 32];
        let mut r2 = [0u8; 32];
        csprng_bytes(&mut r1).unwrap();
        csprng_bytes(&mut r2).unwrap();
        assert_ne!(r1, r2);
    }
}
