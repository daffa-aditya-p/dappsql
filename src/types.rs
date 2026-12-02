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
    /// Exact fixed-point decimal `(precision, scale)`. `(0, 0)` represents unconstrained `NUMERIC`.
    Decimal(u8, u8),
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
            "FLOAT64" | "DOUBLE" | "FLOAT8" => Some(Self::Float64),
            "NUMERIC" | "DECIMAL" | "DEC" => Some(Self::Decimal(0, 0)),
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
            Self::Int8
                | Self::Int16
                | Self::Int32
                | Self::Int64
                | Self::Float32
                | Self::Float64
                | Self::Decimal(_, _)
        )
    }

    pub fn is_integer(&self) -> bool {
        matches!(self, Self::Int8 | Self::Int16 | Self::Int32 | Self::Int64)
    }

    pub fn is_float(&self) -> bool {
        matches!(self, Self::Float32 | Self::Float64)
    }

    pub fn is_decimal(&self) -> bool {
        matches!(self, Self::Decimal(_, _))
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
            Self::Decimal(_, _) => 1700,
            Self::Text | Self::Vector(_) => 25,
            Self::Date => 1082,
            Self::Timestamp => 1114,
            Self::Uuid => 2950,
        }
    }

    /// Reverse PostgreSQL OID lookup for Extended Query Protocol (`Parse` / `Bind`).
    pub fn from_pg_oid(oid: u32) -> Option<Self> {
        match oid {
            16 => Some(Self::Bool),
            17 => Some(Self::Bytes),
            20 => Some(Self::Int64),
            21 => Some(Self::Int16),
            23 => Some(Self::Int32),
            700 => Some(Self::Float32),
            701 => Some(Self::Float64),
            1700 => Some(Self::Decimal(0, 0)),
            1082 => Some(Self::Date),
            1114 | 1184 => Some(Self::Timestamp),
            2950 => Some(Self::Uuid),
            18 | 19 | 25 | 114 | 1042 | 1043 | 3802 => Some(Self::Text),
            _ => None,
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
            Self::Decimal(0, 0) => "NUMERIC".to_string(),
            Self::Decimal(p, s) => format!("NUMERIC({},{})", p, s),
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
            (Decimal(_, _), _) | (_, Decimal(_, _)) => Decimal(0, 0),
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
            Self::Decimal(p, s) => {
                out.push(14);
                out.push(*p);
                out.push(*s);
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
            14 => {
                if bytes.len() < 3 {
                    return Err(crate::dql_err!(
                        ErrorCode::StorageError,
                        "data_type::decode",
                        "truncated decimal precision/scale"
                    ));
                }
                Ok((Self::Decimal(bytes[1], bytes[2]), 3))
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
    /// Exact fixed-point decimal `(mantissa, scale)` representing `mantissa * 10^(-scale)`.
    Decimal(i128, u8),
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
            Self::Decimal(_, _) => Some(DataType::Decimal(0, 0)),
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
    pub fn as_decimal(&self) -> Option<(i128, u8)> {
        match self {
            Self::Int8(v) => Some((*v as i128, 0)),
            Self::Int16(v) => Some((*v as i128, 0)),
            Self::Int32(v) => Some((*v as i128, 0)),
            Self::Int64(v) => Some((*v as i128, 0)),
            Self::Decimal(m, s) => Some((*m, *s)),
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
            Self::Decimal(m, s) => Some(decimal_to_f64(*m, *s)),
            _ => None,
        }
    }

    /// Compare two non-NULL scalar values with exact numeric promotion semantics.
    /// Preserves exact Decimal comparisons, widens `f32 -> f64`, and handles `i64` vs `f64` accurately.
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
            // Exact Decimal vs Decimal / Int comparisons (never loses precision through f64)
            (Decimal(m1, s1), Decimal(m2, s2)) => Ok(cmp_decimal(*m1, *s1, *m2, *s2)),
            (Decimal(m, s), b) if b.as_i64().is_some() => {
                Ok(cmp_decimal(*m, *s, b.as_i64().unwrap() as i128, 0))
            }
            (a, Decimal(m, s)) if a.as_i64().is_some() => {
                Ok(cmp_decimal(a.as_i64().unwrap() as i128, 0, *m, *s))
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

    /// Direction-aware total ordering where `nulls_first` strictly controls NULL placement
    /// regardless of ASC/DESC (so `DESC` only reverses non-NULL ordering, never flipping NULLs).
    #[inline]
    pub fn compare_directed(
        &self,
        other: &Self,
        desc: bool,
        nulls_first: bool,
    ) -> DqlResult<Ordering> {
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
            (false, false) => {
                let ord = self.compare(other)?;
                Ok(if desc { ord.reverse() } else { ord })
            }
        }
    }

    /// Compact binary serialization for catalog persistence (e.g. `ADD COLUMN ... DEFAULT`).
    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        match self {
            Self::Null => out.push(0),
            Self::Bool(v) => {
                out.push(1);
                out.push(u8::from(*v));
            }
            Self::Int8(v) => {
                out.push(2);
                out.push(*v as u8);
            }
            Self::Int16(v) => {
                out.push(3);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::Int32(v) => {
                out.push(4);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::Int64(v) => {
                out.push(5);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::Float32(v) => {
                out.push(6);
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            Self::Float64(v) => {
                out.push(7);
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            Self::Decimal(m, s) => {
                out.push(8);
                out.extend_from_slice(&m.to_le_bytes());
                out.push(*s);
            }
            Self::Text(s) => {
                out.push(9);
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            Self::Bytes(b) => {
                out.push(10);
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(b);
            }
            Self::Date(d) => {
                out.push(11);
                out.extend_from_slice(&d.to_le_bytes());
            }
            Self::Timestamp(ts) => {
                out.push(12);
                out.extend_from_slice(&ts.to_le_bytes());
            }
            Self::Uuid(u) => {
                out.push(13);
                out.extend_from_slice(u);
            }
            Self::Vector(v) => {
                out.push(14);
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for f in v {
                    out.extend_from_slice(&f.to_bits().to_le_bytes());
                }
            }
        }
    }

    pub fn decode_binary(bytes: &[u8]) -> DqlResult<(Self, usize)> {
        if bytes.is_empty() {
            return Err(crate::dql_err!(
                ErrorCode::StorageError,
                "scalar::decode_binary",
                "truncated scalar value"
            ));
        }
        let need = |n: usize| -> DqlResult<()> {
            if bytes.len() < n {
                return Err(crate::dql_err!(
                    ErrorCode::StorageError,
                    "scalar::decode_binary",
                    "truncated scalar payload"
                ));
            }
            Ok(())
        };
        match bytes[0] {
            0 => Ok((Self::Null, 1)),
            1 => {
                need(2)?;
                Ok((Self::Bool(bytes[1] != 0), 2))
            }
            2 => {
                need(2)?;
                Ok((Self::Int8(bytes[1] as i8), 2))
            }
            3 => {
                need(3)?;
                Ok((Self::Int16(i16::from_le_bytes([bytes[1], bytes[2]])), 3))
            }
            4 => {
                need(5)?;
                Ok((
                    Self::Int32(i32::from_le_bytes(bytes[1..5].try_into().unwrap())),
                    5,
                ))
            }
            5 => {
                need(9)?;
                Ok((
                    Self::Int64(i64::from_le_bytes(bytes[1..9].try_into().unwrap())),
                    9,
                ))
            }
            6 => {
                need(5)?;
                Ok((
                    Self::Float32(f32::from_bits(u32::from_le_bytes(
                        bytes[1..5].try_into().unwrap(),
                    ))),
                    5,
                ))
            }
            7 => {
                need(9)?;
                Ok((
                    Self::Float64(f64::from_bits(u64::from_le_bytes(
                        bytes[1..9].try_into().unwrap(),
                    ))),
                    9,
                ))
            }
            8 => {
                need(18)?;
                let m = i128::from_le_bytes(bytes[1..17].try_into().unwrap());
                Ok((Self::Decimal(m, bytes[17]), 18))
            }
            9 => {
                need(5)?;
                let len = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                need(5 + len)?;
                let s = std::str::from_utf8(&bytes[5..5 + len])
                    .map_err(|_| {
                        crate::dql_err!(
                            ErrorCode::StorageError,
                            "scalar::decode_binary",
                            "invalid utf8"
                        )
                    })?
                    .to_string();
                Ok((Self::Text(s), 5 + len))
            }
            10 => {
                need(5)?;
                let len = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                need(5 + len)?;
                Ok((Self::Bytes(bytes[5..5 + len].to_vec()), 5 + len))
            }
            11 => {
                need(5)?;
                Ok((
                    Self::Date(i32::from_le_bytes(bytes[1..5].try_into().unwrap())),
                    5,
                ))
            }
            12 => {
                need(9)?;
                Ok((
                    Self::Timestamp(i64::from_le_bytes(bytes[1..9].try_into().unwrap())),
                    9,
                ))
            }
            13 => {
                need(17)?;
                let mut u = [0u8; 16];
                u.copy_from_slice(&bytes[1..17]);
                Ok((Self::Uuid(u), 17))
            }
            14 => {
                need(5)?;
                let dim = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                let total = 5 + dim.saturating_mul(4);
                need(total)?;
                let mut out = Vec::with_capacity(dim);
                for i in 0..dim {
                    let off = 5 + i * 4;
                    out.push(f32::from_bits(u32::from_le_bytes(
                        bytes[off..off + 4].try_into().unwrap(),
                    )));
                }
                Ok((Self::Vector(out), total))
            }
            other => Err(crate::dql_err!(
                ErrorCode::StorageError,
                "scalar::decode_binary",
                "unknown scalar tag {}",
                other
            )),
        }
    }

    /// Coerce a literal or computed value to a column's declared DataType (used on INSERT/UPDATE/CAST).
    pub fn cast_to(&self, target: &DataType) -> DqlResult<Self> {
        if self.is_null() {
            return Ok(Self::Null);
        }
        match (self, target) {
            (Self::Decimal(m, s), DataType::Decimal(p, ts)) => {
                let (rm, rs) = decimal_fit_column(*m, *s, *p, *ts)?;
                Ok(Self::Decimal(rm, rs))
            }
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
            (v, DataType::Decimal(p, ts)) => {
                let (m, s) = v.to_decimal_strict()?;
                let (rm, rs) = decimal_fit_column(m, s, *p, *ts)?;
                Ok(Self::Decimal(rm, rs))
            }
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
            (Self::Text(s), DataType::Bytes) => {
                if let Some(hex) = s.strip_prefix("\\x").or_else(|| s.strip_prefix("\\X")) {
                    parse_hex_bytes(hex).map(Self::Bytes)
                } else {
                    Ok(Self::Bytes(s.as_bytes().to_vec()))
                }
            }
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
            Self::Decimal(m, s) => {
                let rounded = decimal_rescale(*m, *s, 0)?;
                i64::try_from(rounded).map_err(|_| {
                    crate::dql_err!(
                        ErrorCode::NumericOverflow,
                        "scalar::cast",
                        "decimal value out of range for INT64"
                    )
                })
            }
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
            Self::Decimal(m, s) => Ok(decimal_to_f64(*m, *s)),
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

    fn to_decimal_strict(&self) -> DqlResult<(i128, u8)> {
        match self {
            Self::Int8(v) => Ok((*v as i128, 0)),
            Self::Int16(v) => Ok((*v as i128, 0)),
            Self::Int32(v) => Ok((*v as i128, 0)),
            Self::Int64(v) => Ok((*v as i128, 0)),
            Self::Decimal(m, s) => Ok((*m, *s)),
            Self::Float32(v) => {
                if !v.is_finite() {
                    return Err(crate::dql_err!(
                        ErrorCode::NumericOverflow,
                        "scalar::cast",
                        "cannot cast non-finite float to NUMERIC"
                    ));
                }
                parse_decimal(&v.to_string())
            }
            Self::Float64(v) => {
                if !v.is_finite() {
                    return Err(crate::dql_err!(
                        ErrorCode::NumericOverflow,
                        "scalar::cast",
                        "cannot cast non-finite float to NUMERIC"
                    ));
                }
                parse_decimal(&v.to_string())
            }
            Self::Text(s) => parse_decimal(s),
            Self::Bool(b) => Ok((i128::from(*b), 0)),
            _ => Err(crate::dql_err!(
                ErrorCode::TypeError,
                "scalar::cast",
                "cannot cast {:?} to NUMERIC",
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
            Self::Decimal(m, s) => SqlKey::from_decimal(*m, *s),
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
            Self::Decimal(m, s) => write!(f, "{}", format_decimal(*m, *s)),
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
/// - Unifies Int8/Int16/Int32/Int64 (and exact integer Decimals) so joins match cleanly.
/// - Never collides integers with text (unlike stringifying keys).
/// - Normalizes `-0.0` to `+0.0` and canonicalizes NaN for deterministic hashing & B+Tree ordering.
#[derive(Debug, Clone)]
pub enum SqlKey {
    Null,
    Bool(bool),
    Int(i64),
    Float(u64),        // canonical f64 bits
    Decimal(i128, u8), // normalized (trailing fractional zeros stripped)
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
    pub fn from_decimal(m: i128, s: u8) -> Self {
        let (nm, ns) = decimal_normalize(m, s);
        if ns == 0
            && let Ok(i) = i64::try_from(nm)
        {
            return Self::Int(i);
        }
        Self::Decimal(nm, ns)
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
            Self::Decimal(_, _) => 3,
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
            (Self::Decimal(m1, s1), Self::Decimal(m2, s2)) => {
                cmp_decimal(*m1, *s1, *m2, *s2) == Ordering::Equal
            }
            (Self::Int(a), Self::Decimal(m, s)) => {
                cmp_decimal(*a as i128, 0, *m, *s) == Ordering::Equal
            }
            (Self::Decimal(m, s), Self::Int(b)) => {
                cmp_decimal(*m, *s, *b as i128, 0) == Ordering::Equal
            }
            (Self::Decimal(m, s), Self::Float(b)) => {
                cmp_f64_total(decimal_to_f64(*m, *s), f64::from_bits(*b)) == Ordering::Equal
            }
            (Self::Float(a), Self::Decimal(m, s)) => {
                cmp_f64_total(f64::from_bits(*a), decimal_to_f64(*m, *s)) == Ordering::Equal
            }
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
                // Hash integral floats and decimals identically to Int if exact integer.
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
            Self::Decimal(m, s) => {
                let (nm, ns) = decimal_normalize(*m, *s);
                if ns == 0
                    && let Ok(i) = i64::try_from(nm)
                {
                    2u8.hash(state);
                    i.hash(state);
                } else {
                    10u8.hash(state);
                    nm.hash(state);
                    ns.hash(state);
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
            (Self::Decimal(m1, s1), Self::Decimal(m2, s2)) => cmp_decimal(*m1, *s1, *m2, *s2),
            (Self::Int(a), Self::Decimal(m, s)) => cmp_decimal(*a as i128, 0, *m, *s),
            (Self::Decimal(m, s), Self::Int(b)) => cmp_decimal(*m, *s, *b as i128, 0),
            (Self::Decimal(m, s), Self::Float(b)) => {
                cmp_f64_total(decimal_to_f64(*m, *s), f64::from_bits(*b))
            }
            (Self::Float(a), Self::Decimal(m, s)) => {
                cmp_f64_total(f64::from_bits(*a), decimal_to_f64(*m, *s))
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

// =============================================================================
// Exact Fixed-Point Decimal (NUMERIC / DECIMAL) Engine (up to 38 digits, i128)
// =============================================================================

pub const MAX_DECIMAL_PRECISION: u8 = 38;
pub const MAX_DECIMAL_SCALE: u8 = 38;

#[inline]
pub fn pow10_i128(exp: u8) -> Option<i128> {
    if exp > 38 {
        None
    } else {
        10_i128.checked_pow(exp as u32)
    }
}

#[inline]
pub fn pow10_u128(exp: u8) -> Option<u128> {
    if exp > 38 {
        None
    } else {
        10_u128.checked_pow(exp as u32)
    }
}

/// Strip trailing fractional zeros for canonical hashing/indexing (`1.50` -> `(15, 1)`, `0.00` -> `(0, 0)`).
#[inline]
pub fn decimal_normalize(mut mantissa: i128, mut scale: u8) -> (i128, u8) {
    if mantissa == 0 {
        return (0, 0);
    }
    while scale > 0 && mantissa % 10 == 0 {
        mantissa /= 10;
        scale -= 1;
    }
    (mantissa, scale)
}

/// Parse exact decimal string (e.g. `"0.1"`, `"-1234.5600"`, `"42"`) without ever using IEEE-754 floats.
pub fn parse_decimal(s: &str) -> DqlResult<(i128, u8)> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(crate::dql_err!(
            ErrorCode::TypeError,
            "decimal::parse",
            "cannot parse empty string as NUMERIC"
        ));
    }
    let (neg, rest) = if let Some(r) = trimmed.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (false, r)
    } else {
        (false, trimmed)
    };
    let (int_part, frac_part) = match rest.split_once('.') {
        Some((i, f)) => (i, f),
        None => (rest, ""),
    };
    if (int_part.is_empty() && frac_part.is_empty())
        || !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(crate::dql_err!(
            ErrorCode::TypeError,
            "decimal::parse",
            "invalid NUMERIC literal '{}'",
            s
        ));
    }
    if frac_part.len() > MAX_DECIMAL_SCALE as usize {
        return Err(crate::dql_err!(
            ErrorCode::NumericOverflow,
            "decimal::parse",
            "NUMERIC scale exceeds maximum ({}) in '{}'",
            MAX_DECIMAL_SCALE,
            s
        ));
    }
    let scale = frac_part.len() as u8;
    let mut acc: u128 = 0;
    for b in int_part.bytes().chain(frac_part.bytes()) {
        let d = (b - b'0') as u128;
        acc = acc
            .checked_mul(10)
            .and_then(|v| v.checked_add(d))
            .ok_or_else(|| {
                crate::dql_err!(
                    ErrorCode::NumericOverflow,
                    "decimal::parse",
                    "NUMERIC literal '{}' overflows 128-bit precision",
                    s
                )
            })?;
    }
    let mantissa: i128 = if neg {
        if acc == (i128::MAX as u128) + 1 {
            i128::MIN
        } else if acc <= i128::MAX as u128 {
            -(acc as i128)
        } else {
            return Err(crate::dql_err!(
                ErrorCode::NumericOverflow,
                "decimal::parse",
                "NUMERIC literal '{}' overflows 128-bit precision",
                s
            ));
        }
    } else {
        i128::try_from(acc).map_err(|_| {
            crate::dql_err!(
                ErrorCode::NumericOverflow,
                "decimal::parse",
                "NUMERIC literal '{}' overflows 128-bit precision",
                s
            )
        })?
    };
    Ok((mantissa, scale))
}

/// Format exact decimal preserving declared trailing zeros (`(12345, 2)` -> `"123.45"`, `(3, 1)` -> `"0.3"`).
pub fn format_decimal(mantissa: i128, scale: u8) -> String {
    if scale == 0 {
        return mantissa.to_string();
    }
    let neg = mantissa < 0;
    let abs_u = mantissa.unsigned_abs();
    if let Some(factor) = pow10_u128(scale) {
        let int_part = abs_u / factor;
        let frac_part = abs_u % factor;
        format!(
            "{}{}.{:0width$}",
            if neg { "-" } else { "" },
            int_part,
            frac_part,
            width = scale as usize
        )
    } else {
        let digits = abs_u.to_string();
        let sc = scale as usize;
        let pad = sc.saturating_sub(digits.len());
        format!(
            "{}0.{}{}",
            if neg { "-" } else { "" },
            "0".repeat(pad),
            digits
        )
    }
}

#[inline]
pub fn decimal_to_f64(mantissa: i128, scale: u8) -> f64 {
    if scale == 0 {
        mantissa as f64
    } else {
        (mantissa as f64) / 10_f64.powi(scale as i32)
    }
}

/// Rescale `(mantissa, from_scale)` to `to_scale` using PostgreSQL half-away-from-zero rounding.
pub fn decimal_rescale(mantissa: i128, from_scale: u8, to_scale: u8) -> DqlResult<i128> {
    if from_scale == to_scale {
        return Ok(mantissa);
    }
    if to_scale > from_scale {
        let diff = to_scale - from_scale;
        let factor = pow10_i128(diff).ok_or_else(|| {
            crate::dql_err!(
                ErrorCode::NumericOverflow,
                "decimal::rescale",
                "NUMERIC scale overflow"
            )
        })?;
        mantissa.checked_mul(factor).ok_or_else(|| {
            crate::dql_err!(
                ErrorCode::NumericOverflow,
                "decimal::rescale",
                "NUMERIC overflow during rescaling"
            )
        })
    } else {
        let diff = from_scale - to_scale;
        let Some(factor) = pow10_u128(diff) else {
            return Ok(0);
        };
        let neg = mantissa < 0;
        let abs_u = mantissa.unsigned_abs();
        let mut q = abs_u / factor;
        let r = abs_u % factor;
        if r.saturating_mul(2) >= factor {
            q = q.checked_add(1).ok_or_else(|| {
                crate::dql_err!(
                    ErrorCode::NumericOverflow,
                    "decimal::rescale",
                    "NUMERIC overflow during rounding"
                )
            })?;
        }
        if neg {
            if q == (i128::MAX as u128) + 1 {
                Ok(i128::MIN)
            } else {
                i128::try_from(q).map(|v| -v).map_err(|_| {
                    crate::dql_err!(
                        ErrorCode::NumericOverflow,
                        "decimal::rescale",
                        "NUMERIC overflow during rounding"
                    )
                })
            }
        } else {
            i128::try_from(q).map_err(|_| {
                crate::dql_err!(
                    ErrorCode::NumericOverflow,
                    "decimal::rescale",
                    "NUMERIC overflow during rounding"
                )
            })
        }
    }
}

/// Fit a decimal into a column `NUMERIC(precision, scale)` (where `precision == 0` is unconstrained).
pub fn decimal_fit_column(
    mantissa: i128,
    scale: u8,
    precision: u8,
    target_scale: u8,
) -> DqlResult<(i128, u8)> {
    if precision == 0 {
        return Ok((mantissa, scale));
    }
    let rescaled = decimal_rescale(mantissa, scale, target_scale)?;
    if let Some(limit) = pow10_u128(precision)
        && rescaled.unsigned_abs() >= limit
    {
        return Err(crate::dql_err!(
            ErrorCode::NumericOverflow,
            "decimal::fit",
            "numeric field overflow: value {} exceeds NUMERIC({},{})",
            format_decimal(rescaled, target_scale),
            precision,
            target_scale
        ));
    }
    Ok((rescaled, target_scale))
}

/// Exact overflow-free total comparison of two decimals via Euclidean integer+fraction split.
pub fn cmp_decimal(m1: i128, s1: u8, m2: i128, s2: u8) -> Ordering {
    if s1 == s2 {
        return m1.cmp(&m2);
    }
    let (m1, s1) = decimal_normalize(m1, s1);
    let (m2, s2) = decimal_normalize(m2, s2);
    if s1 == s2 {
        return m1.cmp(&m2);
    }
    let f1 = pow10_i128(s1).unwrap_or(1);
    let f2 = pow10_i128(s2).unwrap_or(1);
    let q1 = m1.div_euclid(f1);
    let q2 = m2.div_euclid(f2);
    match q1.cmp(&q2) {
        Ordering::Equal => {
            let r1 = m1.rem_euclid(f1);
            let r2 = m2.rem_euclid(f2);
            if s1 < s2 {
                let mult = pow10_i128(s2 - s1).unwrap_or(1);
                r1.saturating_mul(mult).cmp(&r2)
            } else {
                let mult = pow10_i128(s1 - s2).unwrap_or(1);
                r1.cmp(&r2.saturating_mul(mult))
            }
        }
        other => other,
    }
}

pub fn decimal_add(m1: i128, s1: u8, m2: i128, s2: u8) -> DqlResult<(i128, u8)> {
    let s = s1.max(s2);
    let a = decimal_rescale(m1, s1, s)?;
    let b = decimal_rescale(m2, s2, s)?;
    let sum = a.checked_add(b).ok_or_else(|| {
        crate::dql_err!(
            ErrorCode::NumericOverflow,
            "decimal::add",
            "NUMERIC overflow"
        )
    })?;
    Ok((sum, s))
}

pub fn decimal_sub(m1: i128, s1: u8, m2: i128, s2: u8) -> DqlResult<(i128, u8)> {
    let s = s1.max(s2);
    let a = decimal_rescale(m1, s1, s)?;
    let b = decimal_rescale(m2, s2, s)?;
    let diff = a.checked_sub(b).ok_or_else(|| {
        crate::dql_err!(
            ErrorCode::NumericOverflow,
            "decimal::sub",
            "NUMERIC overflow"
        )
    })?;
    Ok((diff, s))
}

pub fn decimal_mul(m1: i128, s1: u8, m2: i128, s2: u8) -> DqlResult<(i128, u8)> {
    if let Some(s) = s1.checked_add(s2)
        && s <= MAX_DECIMAL_SCALE
        && let Some(prod) = m1.checked_mul(m2)
    {
        return Ok((prod, s));
    }
    let (n1, ns1) = decimal_normalize(m1, s1);
    let (n2, ns2) = decimal_normalize(m2, s2);
    let s = ns1.saturating_add(ns2);
    if s <= MAX_DECIMAL_SCALE
        && let Some(prod) = n1.checked_mul(n2)
    {
        return Ok((prod, s));
    }
    Err(crate::dql_err!(
        ErrorCode::NumericOverflow,
        "decimal::mul",
        "NUMERIC multiplication overflow"
    ))
}

pub fn decimal_div(m1: i128, s1: u8, m2: i128, s2: u8) -> DqlResult<(i128, u8)> {
    if m2 == 0 {
        return Err(crate::dql_err!(
            ErrorCode::DivisionByZero,
            "decimal::div",
            "division by zero"
        ));
    }
    if m1 == 0 {
        return Ok((0, s1.max(s2)));
    }
    let min_scale = s1.max(s2);
    let (n1, ns1) = decimal_normalize(m1, s1);
    let (n2, ns2) = decimal_normalize(m2, s2);
    let mut target_s = (min_scale.saturating_add(6)).clamp(6, 16);
    loop {
        let shift = (target_s as i32) + (ns2 as i32) - (ns1 as i32);
        let scaled_num = if shift >= 0 {
            pow10_i128(shift as u8).and_then(|f| n1.checked_mul(f))
        } else {
            decimal_rescale(n1, (-shift) as u8, 0).ok()
        };
        if let Some(num) = scaled_num {
            let neg = (num < 0) ^ (n2 < 0);
            let a = num.unsigned_abs();
            let b = n2.unsigned_abs();
            let mut q = a / b;
            let r = a % b;
            if r.saturating_mul(2) >= b {
                q = q.checked_add(1).ok_or_else(|| {
                    crate::dql_err!(
                        ErrorCode::NumericOverflow,
                        "decimal::div",
                        "NUMERIC division overflow"
                    )
                })?;
            }
            let mut signed_q = if neg {
                -(i128::try_from(q).map_err(|_| {
                    crate::dql_err!(
                        ErrorCode::NumericOverflow,
                        "decimal::div",
                        "NUMERIC division overflow"
                    )
                })?)
            } else {
                i128::try_from(q).map_err(|_| {
                    crate::dql_err!(
                        ErrorCode::NumericOverflow,
                        "decimal::div",
                        "NUMERIC division overflow"
                    )
                })?
            };
            let mut out_s = target_s;
            while out_s > min_scale && signed_q % 10 == 0 {
                signed_q /= 10;
                out_s -= 1;
            }
            return Ok((signed_q, out_s));
        }
        if target_s == 0 {
            return Err(crate::dql_err!(
                ErrorCode::NumericOverflow,
                "decimal::div",
                "NUMERIC division overflow"
            ));
        }
        target_s -= 1;
    }
}

pub fn decimal_rem(m1: i128, s1: u8, m2: i128, s2: u8) -> DqlResult<(i128, u8)> {
    if m2 == 0 {
        return Err(crate::dql_err!(
            ErrorCode::DivisionByZero,
            "decimal::rem",
            "modulo by zero"
        ));
    }
    let s = s1.max(s2);
    let a = decimal_rescale(m1, s1, s)?;
    let b = decimal_rescale(m2, s2, s)?;
    Ok((a % b, s))
}

pub fn parse_hex_bytes(hex: &str) -> DqlResult<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return Err(crate::dql_err!(
            ErrorCode::TypeError,
            "bytes::parse",
            "invalid hex bytea length"
        ));
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for i in (0..hex.len()).step_by(2) {
        let byte = u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| {
            crate::dql_err!(
                ErrorCode::TypeError,
                "bytes::parse",
                "invalid hex character in bytea"
            )
        })?;
        out.push(byte);
    }
    Ok(out)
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

/// Exact number of days in Gregorian `(year, month)` accounting for leap years.
fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Parse YYYY-MM-DD to days since Unix epoch (1970-01-01).
pub fn parse_iso_date(s: &str) -> DqlResult<i32> {
    let parts: Vec<&str> = s.trim().split('-').collect();
    if parts.len() != 3 {
        return Err(crate::dql_err!(
            ErrorCode::InvalidDatetime,
            "date::parse",
            "invalid ISO date '{}', expected YYYY-MM-DD",
            s
        ));
    }
    let y: i32 = parts[0].parse().map_err(|_| {
        crate::dql_err!(
            ErrorCode::InvalidDatetime,
            "date::parse",
            "invalid year in '{}'",
            s
        )
    })?;
    let m: u32 = parts[1].parse().map_err(|_| {
        crate::dql_err!(
            ErrorCode::InvalidDatetime,
            "date::parse",
            "invalid month in '{}'",
            s
        )
    })?;
    let d: u32 = parts[2].parse().map_err(|_| {
        crate::dql_err!(
            ErrorCode::InvalidDatetime,
            "date::parse",
            "invalid day in '{}'",
            s
        )
    })?;
    let max_day = days_in_month(y, m);
    if max_day == 0 || d < 1 || d > max_day {
        return Err(crate::dql_err!(
            ErrorCode::InvalidDatetime,
            "date::parse",
            "date/time field value out of range: '{}'",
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
        if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
            return Err(crate::dql_err!(
                ErrorCode::InvalidDatetime,
                "timestamp::parse",
                "invalid fractional seconds in '{}'",
                s
            ));
        }
        let mut padded = frac.chars().take(6).collect::<String>();
        while padded.len() < 6 {
            padded.push('0');
        }
        let us: i64 = padded.parse().map_err(|_| {
            crate::dql_err!(
                ErrorCode::InvalidDatetime,
                "timestamp::parse",
                "invalid fractional seconds in '{}'",
                s
            )
        })?;
        (h, us)
    } else {
        (time_clean, 0)
    };
    let parts: Vec<&str> = hms.split(':').collect();
    if parts.len() != 3 {
        return Err(crate::dql_err!(
            ErrorCode::InvalidDatetime,
            "timestamp::parse",
            "invalid timestamp '{}'",
            s
        ));
    }
    let h: i64 = parts[0].parse().map_err(|_| {
        crate::dql_err!(
            ErrorCode::InvalidDatetime,
            "timestamp::parse",
            "invalid hour in '{}'",
            s
        )
    })?;
    let m: i64 = parts[1].parse().map_err(|_| {
        crate::dql_err!(
            ErrorCode::InvalidDatetime,
            "timestamp::parse",
            "invalid minute in '{}'",
            s
        )
    })?;
    let sec: i64 = parts[2].parse().map_err(|_| {
        crate::dql_err!(
            ErrorCode::InvalidDatetime,
            "timestamp::parse",
            "invalid second in '{}'",
            s
        )
    })?;
    if !(0..=23).contains(&h) || !(0..=59).contains(&m) || !(0..=59).contains(&sec) {
        return Err(crate::dql_err!(
            ErrorCode::InvalidDatetime,
            "timestamp::parse",
            "date/time field value out of range: '{}'",
            s
        ));
    }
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
    fn exact_decimal_arithmetic_rounding_and_keys() {
        let (m1, s1) = parse_decimal("0.1").unwrap();
        let (m2, s2) = parse_decimal("0.2").unwrap();
        let (sum_m, sum_s) = decimal_add(m1, s1, m2, s2).unwrap();
        assert_eq!(format_decimal(sum_m, sum_s), "0.3");

        assert_eq!(
            format_decimal(decimal_fit_column(12345, 3, 10, 2).unwrap().0, 2),
            "12.35"
        );
        assert_eq!(
            format_decimal(decimal_fit_column(-12345, 3, 10, 2).unwrap().0, 2),
            "-12.35"
        );
        assert_eq!(
            decimal_fit_column(100_000, 2, 5, 2).unwrap_err().error_code,
            ErrorCode::NumericOverflow
        );
        assert_eq!(
            ScalarValue::Decimal(4200, 2).to_key(),
            ScalarValue::Int32(42).to_key()
        );
        assert_eq!(
            ScalarValue::Decimal(150, 2).to_key(),
            ScalarValue::Decimal(15, 1).to_key()
        );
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
