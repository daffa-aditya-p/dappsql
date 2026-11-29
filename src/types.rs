use std::cmp::Ordering;
use std::fmt::{Display, Formatter};
use std::hash::{Hash, Hasher};

use crate::error::{DqlResult, ErrorCode};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DataType {
    Int8,
    Int16,
    Int32,
    Int64,
    Float32,
    Float64,
    Bool,
    Text,
    Bytes,
    Date,
    Timestamp,
    Uuid,
    Vector(usize),
}

impl DataType {
    pub fn parse(input: &str) -> Option<Self> {
        match input.to_ascii_uppercase().as_str() {
            "INT8" | "TINYINT" => Some(Self::Int8),
            "INT16" | "SMALLINT" | "INT2" | "SMALLSERIAL" | "SERIAL2" => Some(Self::Int16),
            "INT32" | "INT" | "INTEGER" | "INT4" | "SERIAL" | "SERIAL4" => Some(Self::Int32),
            "INT64" | "BIGINT" | "BIGSERIAL" | "SERIAL8" => Some(Self::Int64),
            "FLOAT32" | "REAL" | "FLOAT4" | "FLOAT" => Some(Self::Float32),
            "FLOAT64" | "DOUBLE" | "FLOAT8" | "NUMERIC" | "DECIMAL" => Some(Self::Float64),
            "BOOL" | "BOOLEAN" => Some(Self::Bool),
            "TEXT" | "VARCHAR" | "CHAR" | "CHARACTER" | "STRING" | "JSON" | "JSONB" => {
                Some(Self::Text)
            }
            "BYTES" | "BYTEA" | "BLOB" | "VARBINARY" | "BINARY" => Some(Self::Bytes),
            "DATE" => Some(Self::Date),
            "TIMESTAMP" | "TIMESTAMPTZ" | "DATETIME" => Some(Self::Timestamp),
            "UUID" => Some(Self::Uuid),
            _ => None,
        }
    }

    pub fn is_numeric(&self) -> bool {
        matches!(
            self,
            Self::Int8 | Self::Int16 | Self::Int32 | Self::Int64 | Self::Float32 | Self::Float64
        )
    }

    pub fn is_integer(&self) -> bool {
        matches!(self, Self::Int8 | Self::Int16 | Self::Int32 | Self::Int64)
    }

    pub fn is_float(&self) -> bool {
        matches!(self, Self::Float32 | Self::Float64)
    }

    /// PostgreSQL OID mapping for wire protocol compatibility.
    pub fn pg_oid(&self) -> u32 {
        match self {
            Self::Bool => 16,
            Self::Bytes => 17,
            Self::Int8 | Self::Int16 => 21,
            Self::Int32 => 23,
            Self::Int64 => 20,
            Self::Float32 => 700,
            Self::Float64 => 701,
            Self::Text | Self::Vector(_) => 25,
            Self::Date => 1082,
            Self::Timestamp => 1114,
            Self::Uuid => 2950,
        }
    }

    pub fn type_name(&self) -> String {
        match self {
            Self::Int8 => "INT8".to_string(),
            Self::Int16 => "INT16".to_string(),
            Self::Int32 => "INT32".to_string(),
            Self::Int64 => "INT64".to_string(),
            Self::Float32 => "FLOAT32".to_string(),
            Self::Float64 => "FLOAT64".to_string(),
            Self::Bool => "BOOL".to_string(),
            Self::Text => "TEXT".to_string(),
            Self::Bytes => "BYTES".to_string(),
            Self::Date => "DATE".to_string(),
            Self::Timestamp => "TIMESTAMP".to_string(),
            Self::Uuid => "UUID".to_string(),
            Self::Vector(d) => format!("VECTOR({})", d),
        }
    }

    /// Type promotion for numeric operations.
    pub fn promote_numeric(a: &Self, b: &Self) -> Self {
        use DataType::*;
        match (a, b) {
            (Float64, _) | (_, Float64) => Float64,
            (Float32, _) | (_, Float32) => Float64,
            (Int64, _) | (_, Int64) => Int64,
            (Int32, _) | (_, Int32) => Int32,
            (Int16, _) | (_, Int16) => Int16,
            _ => Int8,
        }
    }

    /// Binary tag for catalog serialization.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        match self {
            Self::Int8 => out.push(1),
            Self::Int16 => out.push(2),
            Self::Int32 => out.push(3),
            Self::Int64 => out.push(4),
            Self::Float32 => out.push(5),
            Self::Float64 => out.push(6),
            Self::Bool => out.push(7),
            Self::Text => out.push(8),
            Self::Bytes => out.push(9),
            Self::Date => out.push(10),
            Self::Timestamp => out.push(11),
            Self::Uuid => out.push(12),
            Self::Vector(d) => {
                out.push(13);
                out.extend_from_slice(&(*d as u32).to_le_bytes());
            }
        }
    }

    pub fn decode_from(bytes: &[u8]) -> DqlResult<(Self, usize)> {
        if bytes.is_empty() {
            return Err(crate::dql_err!(
                ErrorCode::StorageError,
                "data_type::decode",
                "truncated data type"
            ));
        }
        match bytes[0] {
            1 => Ok((Self::Int8, 1)),
            2 => Ok((Self::Int16, 1)),
            3 => Ok((Self::Int32, 1)),
            4 => Ok((Self::Int64, 1)),
            5 => Ok((Self::Float32, 1)),
            6 => Ok((Self::Float64, 1)),
            7 => Ok((Self::Bool, 1)),
            8 => Ok((Self::Text, 1)),
            9 => Ok((Self::Bytes, 1)),
            10 => Ok((Self::Date, 1)),
            11 => Ok((Self::Timestamp, 1)),
            12 => Ok((Self::Uuid, 1)),
            13 => {
                if bytes.len() < 5 {
                    return Err(crate::dql_err!(
                        ErrorCode::StorageError,
                        "data_type::decode",
                        "truncated vector dimension"
                    ));
                }
                let dim = u32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as usize;
                Ok((Self::Vector(dim), 5))
            }
            tag => Err(crate::dql_err!(
                ErrorCode::StorageError,
                "data_type::decode",
                "unknown data type tag {}",
                tag
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScalarValue {
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(i64),
    Float32(f32),
    Float64(f64),
    Bool(bool),
    Text(String),
    Bytes(Vec<u8>),
    Date(i32),
    Timestamp(i64),
    Uuid([u8; 16]),
    Vector(Vec<f32>),
    Null,
}

impl ScalarValue {
    #[inline]
    pub fn data_type(&self) -> Option<DataType> {
        match self {
            Self::Int8(_) => Some(DataType::Int8),
            Self::Int16(_) => Some(DataType::Int16),
            Self::Int32(_) => Some(DataType::Int32),
            Self::Int64(_) => Some(DataType::Int64),
            Self::Float32(_) => Some(DataType::Float32),
            Self::Float64(_) => Some(DataType::Float64),
            Self::Bool(_) => Some(DataType::Bool),
            Self::Text(_) => Some(DataType::Text),
            Self::Bytes(_) => Some(DataType::Bytes),
            Self::Date(_) => Some(DataType::Date),
            Self::Timestamp(_) => Some(DataType::Timestamp),
            Self::Uuid(_) => Some(DataType::Uuid),
            Self::Vector(v) => Some(DataType::Vector(v.len())),
            Self::Null => None,
        }
    }

    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int8(v) => Some(*v as i64),
            Self::Int16(v) => Some(*v as i64),
            Self::Int32(v) => Some(*v as i64),
            Self::Int64(v) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int8(v) => Some(*v as f64),
            Self::Int16(v) => Some(*v as f64),
            Self::Int32(v) => Some(*v as f64),
            Self::Int64(v) => Some(*v as f64),
            Self::Float32(v) => Some(*v as f64),
            Self::Float64(v) => Some(*v),
            _ => None,
        }
    }

    /// Compare two non-NULL scalar values with exact numeric promotion semantics.
    /// Widens `f32 -> f64` (never narrows `f64 -> f32`) and handles `i64` vs `f64` accurately.
    pub fn compare(&self, other: &Self) -> DqlResult<Ordering> {
        use ScalarValue::*;
        match (self, other) {
            (Null, _) | (_, Null) => Err(crate::dql_err!(
                ErrorCode::TypeError,
                "scalar::compare",
                "cannot compare NULL values"
            )),
            // Fast exact integer paths
            (Int8(a), Int8(b)) => Ok(a.cmp(b)),
            (Int16(a), Int16(b)) => Ok(a.cmp(b)),
            (Int32(a), Int32(b)) => Ok(a.cmp(b)),
            (Int64(a), Int64(b)) => Ok(a.cmp(b)),
            // Mixed integer paths -> widen to i64
            (a, b) if a.as_i64().is_some() && b.as_i64().is_some() => {
                Ok(a.as_i64().unwrap().cmp(&b.as_i64().unwrap()))
            }
            // Exact i64 vs f64 comparison (avoids precision loss above 2^53)
            (Int64(a), Float64(b)) => Ok(cmp_i64_f64(*a, *b)),
            (Float64(a), Int64(b)) => Ok(cmp_i64_f64(*b, *a).reverse()),
            (Int64(a), Float32(b)) => Ok(cmp_i64_f64(*a, *b as f64)),
            (Float32(a), Int64(b)) => Ok(cmp_i64_f64(*b, *a as f64).reverse()),
            // Other float / numeric combinations -> widen to f64 with total float order (NaN > all)
            (a, b) if a.as_f64().is_some() && b.as_f64().is_some() => {
                Ok(cmp_f64_total(a.as_f64().unwrap(), b.as_f64().unwrap()))
            }
            (Bool(a), Bool(b)) => Ok(a.cmp(b)),
            (Text(a), Text(b)) => Ok(a.cmp(b)),
            (Bytes(a), Bytes(b)) => Ok(a.cmp(b)),
            (Date(a), Date(b)) => Ok(a.cmp(b)),
            (Timestamp(a), Timestamp(b)) => Ok(a.cmp(b)),
            (Uuid(a), Uuid(b)) => Ok(a.cmp(b)),
            (Vector(a), Vector(b)) => {
                for (x, y) in a.iter().zip(b.iter()) {
                    let ord = cmp_f64_total(*x as f64, *y as f64);
                    if ord != Ordering::Equal {
                        return Ok(ord);
                    }
                }
                Ok(a.len().cmp(&b.len()))
            }
            _ => Err(crate::dql_err!(
                ErrorCode::TypeError,
                "scalar::compare",
                "incompatible types for comparison: {:?} vs {:?}",
                self.data_type(),
                other.data_type()
            )),
        }
    }

    /// Total ordering including NULLs (used for sorting & B+Tree indexes).
    /// By default NULLs sort last in ASC order (PostgreSQL convention).
    pub fn total_cmp(&self, other: &Self, nulls_first: bool) -> DqlResult<Ordering> {
        match (self.is_null(), other.is_null()) {
            (true, true) => Ok(Ordering::Equal),
            (true, false) => Ok(if nulls_first {
                Ordering::Less
            } else {
                Ordering::Greater
            }),
            (false, true) => Ok(if nulls_first {
                Ordering::Greater
            } else {
                Ordering::Less
            }),
            (false, false) => self.compare(other),
        }
    }

    /// Coerce a literal or computed value to a column's declared DataType (used on INSERT/UPDATE/CAST).
    pub fn cast_to(&self, target: &DataType) -> DqlResult<Self> {
        if self.is_null() {
            return Ok(Self::Null);
        }
        match (self, target) {
            (v, t) if v.data_type().as_ref() == Some(t) => Ok(v.clone()),
            (_, DataType::Text) => Ok(Self::Text(self.to_string())),
            (v, DataType::Int8) => {
                let n = v.to_i64_strict()?;
                i8::try_from(n).map(Self::Int8).map_err(|_| {
                    crate::dql_err!(
                        ErrorCode::NumericOverflow,
                        "scalar::cast",
                        "value {} out of range for INT8",
                        n
                    )
                })
            }
            (v, DataType::Int16) => {
                let n = v.to_i64_strict()?;
                i16::try_from(n).map(Self::Int16).map_err(|_| {
                    crate::dql_err!(
                        ErrorCode::NumericOverflow,
                        "scalar::cast",
                        "value {} out of range for INT16",
                        n
                    )
                })
            }
            (v, DataType::Int32) => {
                let n = v.to_i64_strict()?;
                i32::try_from(n).map(Self::Int32).map_err(|_| {
                    crate::dql_err!(
                        ErrorCode::NumericOverflow,
                        "scalar::cast",
                        "value {} out of range for INT32",
                        n
                    )
                })
            }
            (v, DataType::Int64) => Ok(Self::Int64(v.to_i64_strict()?)),
            (v, DataType::Float32) => Ok(Self::Float32(v.to_f64_strict()? as f32)),
            (v, DataType::Float64) => Ok(Self::Float64(v.to_f64_strict()?)),
            (Self::Bool(b), DataType::Bool) => Ok(Self::Bool(*b)),
            (Self::Text(s), DataType::Bool) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "t" | "1" | "yes" | "on" => Ok(Self::Bool(true)),
                "false" | "f" | "0" | "no" | "off" => Ok(Self::Bool(false)),
                _ => Err(crate::dql_err!(
                    ErrorCode::TypeError,
                    "scalar::cast",
                    "cannot cast '{}' to BOOL",
                    s
                )),
            },
            (v, DataType::Bool) if v.as_i64().is_some() => Ok(Self::Bool(v.as_i64().unwrap() != 0)),
            (Self::Text(s), DataType::Bytes) => Ok(Self::Bytes(s.as_bytes().to_vec())),
            (Self::Text(s), DataType::Date) => parse_iso_date(s).map(Self::Date),
            (Self::Int32(d), DataType::Date) => Ok(Self::Date(*d)),
            (Self::Int64(d), DataType::Date) => Ok(Self::Date(*d as i32)),
            (Self::Text(s), DataType::Timestamp) => parse_iso_timestamp(s).map(Self::Timestamp),
            (Self::Int64(t), DataType::Timestamp) => Ok(Self::Timestamp(*t)),
            (Self::Date(d), DataType::Timestamp) => Ok(Self::Timestamp(*d as i64 * 86_400_000_000)),
            (Self::Text(s), DataType::Uuid) => parse_uuid(s).map(Self::Uuid),
            (Self::Text(s), DataType::Vector(dim)) => parse_vector(s, *dim).map(Self::Vector),
            (Self::Vector(v), DataType::Vector(dim)) if v.len() == *dim => {
                Ok(Self::Vector(v.clone()))
            }
            _ => Err(crate::dql_err!(
                ErrorCode::TypeError,
                "scalar::cast",
                "cannot cast {:?} to {:?}",
                self.data_type(),
                target
            )),
        }
    }

    fn to_i64_strict(&self) -> DqlResult<i64> {
        match self {
            Self::Int8(v) => Ok(*v as i64),
            Self::Int16(v) => Ok(*v as i64),
            Self::Int32(v) => Ok(*v as i64),
            Self::Int64(v) => Ok(*v),
            Self::Float32(v) => Ok(*v as i64),
            Self::Float64(v) => Ok(*v as i64),
            Self::Bool(b) => Ok(i64::from(*b)),
            Self::Text(s) => s.trim().parse::<i64>().map_err(|_| {
                crate::dql_err!(
                    ErrorCode::TypeError,
                    "scalar::cast",
                    "cannot cast '{}' to integer",
                    s
                )
            }),
            _ => Err(crate::dql_err!(
                ErrorCode::TypeError,
                "scalar::cast",
                "cannot cast {:?} to integer",
                self.data_type()
            )),
        }
    }

    fn to_f64_strict(&self) -> DqlResult<f64> {
        match self {
            Self::Int8(v) => Ok(*v as f64),
            Self::Int16(v) => Ok(*v as f64),
            Self::Int32(v) => Ok(*v as f64),
            Self::Int64(v) => Ok(*v as f64),
            Self::Float32(v) => Ok(*v as f64),
            Self::Float64(v) => Ok(*v),
            Self::Text(s) => s.trim().parse::<f64>().map_err(|_| {
                crate::dql_err!(
                    ErrorCode::TypeError,
                    "scalar::cast",
                    "cannot cast '{}' to float",
                    s
                )
            }),
            _ => Err(crate::dql_err!(
                ErrorCode::TypeError,
                "scalar::cast",
                "cannot cast {:?} to float",
                self.data_type()
            )),
        }
    }

    /// Convert to canonical hashable/orderable key for HashJoin, HashAggregate, DISTINCT, and B+Tree indexes.
    pub fn to_key(&self) -> SqlKey {
        match self {
            Self::Null => SqlKey::Null,
            Self::Bool(b) => SqlKey::Bool(*b),
            Self::Int8(v) => SqlKey::Int(*v as i64),
            Self::Int16(v) => SqlKey::Int(*v as i64),
            Self::Int32(v) => SqlKey::Int(*v as i64),
            Self::Int64(v) => SqlKey::Int(*v),
            Self::Float32(v) => SqlKey::from_f64(*v as f64),
            Self::Float64(v) => SqlKey::from_f64(*v),
            Self::Text(s) => SqlKey::Text(s.clone()),
            Self::Bytes(b) => SqlKey::Bytes(b.clone()),
            Self::Date(d) => SqlKey::Date(*d),
            Self::Timestamp(t) => SqlKey::Timestamp(*t),
            Self::Uuid(u) => SqlKey::Uuid(*u),
            Self::Vector(v) => SqlKey::Vector(v.iter().map(|x| canonical_f32_bits(*x)).collect()),
        }
    }
}

impl Display for ScalarValue {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Int8(v) => write!(f, "{}", v),
            Self::Int16(v) => write!(f, "{}", v),
            Self::Int32(v) => write!(f, "{}", v),
            Self::Int64(v) => write!(f, "{}", v),
            Self::Float32(v) => write!(f, "{}", v),
            Self::Float64(v) => write!(f, "{}", v),
            Self::Bool(v) => write!(f, "{}", if *v { "true" } else { "false" }),
            Self::Text(v) => write!(f, "{}", v),
            Self::Bytes(v) => {
                write!(f, "\\x")?;
                for b in v {
                    write!(f, "{:02x}", b)?;
                }
                Ok(())
            }
            Self::Date(days) => write!(f, "{}", format_iso_date(*days)),
            Self::Timestamp(us) => write!(f, "{}", format_iso_timestamp(*us)),
            Self::Uuid(u) => write!(
                f,
                "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
                u[0],
                u[1],
                u[2],
                u[3],
                u[4],
                u[5],
                u[6],
                u[7],
                u[8],
                u[9],
                u[10],
                u[11],
                u[12],
                u[13],
                u[14],
                u[15]
            ),
            Self::Vector(v) => {
                write!(f, "[")?;
                for (i, x) in v.iter().enumerate() {
                    if i > 0 {
                        write!(f, ",")?;
                    }
                    write!(f, "{}", x)?;
                }
                write!(f, "]")
            }
            Self::Null => write!(f, "NULL"),
        }
    }
}

/// Canonical, type-safe, hashable and totally-ordered key.
/// - Unifies Int8/Int16/Int32/Int64 so joins between INT32 and INT64 match cleanly.
/// - Never collides integers with text (unlike stringifying keys).
/// - Normalizes `-0.0` to `+0.0` and canonicalizes NaN for deterministic hashing & B+Tree ordering.
#[derive(Debug, Clone)]
pub enum SqlKey {
    Null,
    Bool(bool),
    Int(i64),
    Float(u64), // canonical f64 bits
    Text(String),
    Bytes(Vec<u8>),
    Date(i32),
    Timestamp(i64),
    Uuid([u8; 16]),
    Vector(Vec<u32>),
}

impl SqlKey {
    #[inline]
    pub fn from_f64(v: f64) -> Self {
        if v.is_nan() {
            Self::Float(f64::NAN.to_bits())
        } else if v == 0.0 {
            Self::Float(0.0_f64.to_bits())
        } else {
            Self::Float(v.to_bits())
        }
    }

    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[inline]
    fn type_rank(&self) -> u8 {
        match self {
            Self::Bool(_) => 1,
            Self::Int(_) => 2,
            Self::Float(_) => 3,
            Self::Text(_) => 4,
            Self::Bytes(_) => 5,
            Self::Date(_) => 6,
            Self::Timestamp(_) => 7,
            Self::Uuid(_) => 8,
            Self::Vector(_) => 9,
            Self::Null => 255, // NULLS LAST by default
        }
    }
}

impl PartialEq for SqlKey {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a == b,
            (Self::Int(a), Self::Float(b)) => {
                cmp_i64_f64(*a, f64::from_bits(*b)) == Ordering::Equal
            }
            (Self::Float(a), Self::Int(b)) => {
                cmp_i64_f64(*b, f64::from_bits(*a)) == Ordering::Equal
            }
            (Self::Text(a), Self::Text(b)) => a == b,
            (Self::Bytes(a), Self::Bytes(b)) => a == b,
            (Self::Date(a), Self::Date(b)) => a == b,
            (Self::Timestamp(a), Self::Timestamp(b)) => a == b,
            (Self::Uuid(a), Self::Uuid(b)) => a == b,
            (Self::Vector(a), Self::Vector(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for SqlKey {}

impl Hash for SqlKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Null => 0u8.hash(state),
            Self::Bool(b) => {
                1u8.hash(state);
                b.hash(state);
            }
            Self::Int(i) => {
                // Hash integral floats identically to Int if exact integer.
                2u8.hash(state);
                i.hash(state);
            }
            Self::Float(bits) => {
                let f = f64::from_bits(*bits);
                if f.is_finite()
                    && f.fract() == 0.0
                    && f >= i64::MIN as f64
                    && f < 9223372036854775808.0
                {
                    2u8.hash(state);
                    (f as i64).hash(state);
                } else {
                    3u8.hash(state);
                    bits.hash(state);
                }
            }
            Self::Text(s) => {
                4u8.hash(state);
                s.hash(state);
            }
            Self::Bytes(b) => {
                5u8.hash(state);
                b.hash(state);
            }
            Self::Date(d) => {
                6u8.hash(state);
                d.hash(state);
            }
            Self::Timestamp(t) => {
                7u8.hash(state);
                t.hash(state);
            }
            Self::Uuid(u) => {
                8u8.hash(state);
                u.hash(state);
            }
            Self::Vector(v) => {
                9u8.hash(state);
                v.hash(state);
            }
        }
    }
}

impl PartialOrd for SqlKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SqlKey {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Null, Self::Null) => Ordering::Equal,
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            (Self::Int(a), Self::Int(b)) => a.cmp(b),
            (Self::Float(a), Self::Float(b)) => {
                cmp_f64_total(f64::from_bits(*a), f64::from_bits(*b))
            }
            (Self::Int(a), Self::Float(b)) => cmp_i64_f64(*a, f64::from_bits(*b)),
            (Self::Float(a), Self::Int(b)) => cmp_i64_f64(*b, f64::from_bits(*a)).reverse(),
            (Self::Text(a), Self::Text(b)) => a.cmp(b),
            (Self::Bytes(a), Self::Bytes(b)) => a.cmp(b),
            (Self::Date(a), Self::Date(b)) => a.cmp(b),
            (Self::Timestamp(a), Self::Timestamp(b)) => a.cmp(b),
            (Self::Uuid(a), Self::Uuid(b)) => a.cmp(b),
            (Self::Vector(a), Self::Vector(b)) => a.cmp(b),
            _ => self.type_rank().cmp(&other.type_rank()),
        }
    }
}

/// Composite key for multi-column B+Tree indexes and multi-column GROUP BY / HashJoin.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CompositeKey(pub Vec<SqlKey>);

impl CompositeKey {
    pub fn single(key: SqlKey) -> Self {
        Self(vec![key])
    }

    pub fn has_null(&self) -> bool {
        self.0.iter().any(SqlKey::is_null)
    }
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v.is_nan() {
        f32::NAN.to_bits()
    } else if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Total ordering for f64: -Inf < finite < +Inf < NaN, with -0.0 == +0.0.
#[inline]
pub fn cmp_f64_total(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if a == b {
                Ordering::Equal
            } else if a < b {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        }
    }
}

/// Exact comparison between i64 and f64 (handles full 64-bit integer precision).
#[inline]
pub fn cmp_i64_f64(i: i64, f: f64) -> Ordering {
    if f.is_nan() {
        return Ordering::Less; // NaN sorts highest
    }
    if f < -9_223_372_036_854_775_808.0 {
        return Ordering::Greater;
    }
    if f >= 9_223_372_036_854_775_808.0 {
        return Ordering::Less;
    }
    let truncated = f.trunc() as i64;
    match i.cmp(&truncated) {
        Ordering::Equal => {
            let frac = f.fract();
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
        other => other,
    }
}

/// Parse YYYY-MM-DD to days since Unix epoch (1970-01-01).
pub fn parse_iso_date(s: &str) -> DqlResult<i32> {
    let parts: Vec<&str> = s.trim().split('-').collect();
    if parts.len() != 3 {
        return Err(crate::dql_err!(
            ErrorCode::TypeError,
            "date::parse",
            "invalid ISO date '{}', expected YYYY-MM-DD",
            s
        ));
    }
    let y: i32 = parts[0].parse().map_err(|_| {
        crate::dql_err!(
            ErrorCode::TypeError,
            "date::parse",
            "invalid year in '{}'",
            s
        )
    })?;
    let m: u32 = parts[1].parse().map_err(|_| {
        crate::dql_err!(
            ErrorCode::TypeError,
            "date::parse",
            "invalid month in '{}'",
            s
        )
    })?;
    let d: u32 = parts[2].parse().map_err(|_| {
        crate::dql_err!(
            ErrorCode::TypeError,
            "date::parse",
            "invalid day in '{}'",
            s
        )
    })?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return Err(crate::dql_err!(
            ErrorCode::TypeError,
            "date::parse",
            "date out of range '{}'",
            s
        ));
    }
    Ok(days_from_civil(y, m, d))
}

/// Howard Hinnant's civil-to-days algorithm (exact proleptic Gregorian calendar).
fn days_from_civil(y: i32, m: u32, d: u32) -> i32 {
    let y = y - i32::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u32;
    let doy = (153 * (m + if m > 2 { 0 } else { 12 } - 3) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i32 - 719_468
}

pub fn civil_from_days(z: i32) -> (i32, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i32 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + i32::from(m <= 2), m, d)
}

pub fn format_iso_date(days: i32) -> String {
    let (y, m, d) = civil_from_days(days);
    format!("{:04}-{:02}-{:02}", y, m, d)
}

pub fn parse_iso_timestamp(s: &str) -> DqlResult<i64> {
    let trimmed = s.trim();
    if let Ok(us) = trimmed.parse::<i64>() {
        return Ok(us);
    }
    let (date_part, time_part) = if let Some((d, t)) = trimmed.split_once('T') {
        (d, t)
    } else if let Some((d, t)) = trimmed.split_once(' ') {
        (d, t)
    } else {
        let days = parse_iso_date(trimmed)?;
        return Ok(days as i64 * 86_400_000_000);
    };
    let days = parse_iso_date(date_part)?;
    let time_clean = time_part.trim_end_matches('Z');
    let (hms, frac_us) = if let Some((h, frac)) = time_clean.split_once('.') {
        let mut padded = frac.chars().take(6).collect::<String>();
        while padded.len() < 6 {
            padded.push('0');
        }
        let us: i64 = padded.parse().unwrap_or(0);
        (h, us)
    } else {
        (time_clean, 0)
    };
    let parts: Vec<&str> = hms.split(':').collect();
    if parts.len() != 3 {
        return Err(crate::dql_err!(
            ErrorCode::TypeError,
            "timestamp::parse",
            "invalid timestamp '{}'",
            s
        ));
    }
    let h: i64 = parts[0].parse().unwrap_or(0);
    let m: i64 = parts[1].parse().unwrap_or(0);
    let sec: i64 = parts[2].parse().unwrap_or(0);
    Ok(days as i64 * 86_400_000_000 + (h * 3600 + m * 60 + sec) * 1_000_000 + frac_us)
}

pub fn format_iso_timestamp(us: i64) -> String {
    let secs = us.div_euclid(1_000_000);
    let rem_us = us.rem_euclid(1_000_000);
    let days = secs.div_euclid(86_400) as i32;
    let rem_secs = secs.rem_euclid(86_400);
    let h = rem_secs / 3600;
    let m = (rem_secs % 3600) / 60;
    let s = rem_secs % 60;
    let (y, mo, d) = civil_from_days(days);
    if rem_us == 0 {
        format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", y, mo, d, h, m, s)
    } else {
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:06}",
            y, mo, d, h, m, s, rem_us
        )
    }
}

pub fn parse_uuid(s: &str) -> DqlResult<[u8; 16]> {
    let hex: String = s.trim().chars().filter(|c| *c != '-').collect();
    if hex.len() != 32 {
        return Err(crate::dql_err!(
            ErrorCode::TypeError,
            "uuid::parse",
            "invalid UUID '{}'",
            s
        ));
    }
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).map_err(|_| {
            crate::dql_err!(ErrorCode::TypeError, "uuid::parse", "invalid UUID '{}'", s)
        })?;
    }
    Ok(out)
}

pub fn parse_vector(s: &str, expected_dim: usize) -> DqlResult<Vec<f32>> {
    let inner = s.trim().trim_start_matches('[').trim_end_matches(']');
    let vals: Vec<f32> = if inner.trim().is_empty() {
        Vec::new()
    } else {
        inner
            .split(',')
            .map(|p| {
                p.trim().parse::<f32>().map_err(|_| {
                    crate::dql_err!(
                        ErrorCode::TypeError,
                        "vector::parse",
                        "invalid float '{}' in vector",
                        p
                    )
                })
            })
            .collect::<DqlResult<Vec<_>>>()?
    };
    if vals.len() != expected_dim {
        return Err(crate::dql_err!(
            ErrorCode::TypeError,
            "vector::parse",
            "vector dimension mismatch: expected {}, got {}",
            expected_dim,
            vals.len()
        ));
    }
    Ok(vals)
}

pub type Row = Vec<ScalarValue>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_comparison_precision_and_widening() {
        // f32 vs f64 widens f32 -> f64 (fixes old truncation bug)
        let a = ScalarValue::Float32(1.5);
        let b = ScalarValue::Float64(1.50000001);
        assert_eq!(a.compare(&b).unwrap(), Ordering::Less);

        // Large i64 vs f64 comparison
        let big = ScalarValue::Int64(9_007_199_254_740_993); // 2^53 + 1
        let flt = ScalarValue::Float64(9_007_199_254_740_992.0); // 2^53
        assert_eq!(big.compare(&flt).unwrap(), Ordering::Greater);
    }

    #[test]
    fn sql_key_type_safety_and_int_unification() {
        assert_eq!(
            ScalarValue::Int32(42).to_key(),
            ScalarValue::Int64(42).to_key()
        );
        assert_ne!(
            ScalarValue::Int32(42).to_key(),
            ScalarValue::Text("42".to_string()).to_key()
        );
        assert_ne!(
            ScalarValue::Null.to_key(),
            ScalarValue::Text("NULL".to_string()).to_key()
        );
    }

    #[test]
    fn iso_date_and_timestamp_round_trip() {
        let days = parse_iso_date("2026-06-02").unwrap();
        assert_eq!(format_iso_date(days), "2026-06-02");
        let ts = parse_iso_timestamp("2026-06-02 14:30:05.123456").unwrap();
        assert_eq!(format_iso_timestamp(ts), "2026-06-02 14:30:05.123456");
    }
}
