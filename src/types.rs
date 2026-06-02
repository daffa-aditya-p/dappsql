use std::cmp::Ordering;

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
            "INT8" => Some(Self::Int8),
            "INT16" | "SMALLINT" => Some(Self::Int16),
            "INT32" | "INT" | "INTEGER" => Some(Self::Int32),
            "INT64" | "BIGINT" => Some(Self::Int64),
            "FLOAT32" | "REAL" => Some(Self::Float32),
            "FLOAT64" | "DOUBLE" => Some(Self::Float64),
            "BOOL" | "BOOLEAN" => Some(Self::Bool),
            "TEXT" => Some(Self::Text),
            "BYTES" | "BYTEA" => Some(Self::Bytes),
            "DATE" => Some(Self::Date),
            "TIMESTAMP" => Some(Self::Timestamp),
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

    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    pub fn compare(&self, other: &Self) -> DqlResult<Ordering> {
        use ScalarValue::*;
        match (self, other) {
            (Null, _) | (_, Null) => Err(crate::dql_err!(
                ErrorCode::TypeError,
                "scalar::compare",
                "cannot compare NULL values"
            )),
            (Int8(a), Int8(b)) => Ok(a.cmp(b)),
            (Int16(a), Int16(b)) => Ok(a.cmp(b)),
            (Int32(a), Int32(b)) => Ok(a.cmp(b)),
            (Int64(a), Int64(b)) => Ok(a.cmp(b)),
            (Float32(a), Float32(b)) => Ok(a.partial_cmp(b).unwrap_or(Ordering::Equal)),
            (Float64(a), Float64(b)) => Ok(a.partial_cmp(b).unwrap_or(Ordering::Equal)),
            (Bool(a), Bool(b)) => Ok(a.cmp(b)),
            (Text(a), Text(b)) => Ok(a.cmp(b)),
            (Bytes(a), Bytes(b)) => Ok(a.cmp(b)),
            (Date(a), Date(b)) => Ok(a.cmp(b)),
            (Timestamp(a), Timestamp(b)) => Ok(a.cmp(b)),
            (Uuid(a), Uuid(b)) => Ok(a.cmp(b)),
            (Int8(a), Int16(b)) => Ok((*a as i16).cmp(b)),
            (Int8(a), Int32(b)) => Ok((*a as i32).cmp(b)),
            (Int8(a), Int64(b)) => Ok((*a as i64).cmp(b)),
            (Int16(a), Int8(b)) => Ok(a.cmp(&(*b as i16))),
            (Int16(a), Int32(b)) => Ok((*a as i32).cmp(b)),
            (Int16(a), Int64(b)) => Ok((*a as i64).cmp(b)),
            (Int32(a), Int8(b)) => Ok(a.cmp(&(*b as i32))),
            (Int32(a), Int16(b)) => Ok(a.cmp(&(*b as i32))),
            (Int32(a), Int64(b)) => Ok((*a as i64).cmp(b)),
            (Int64(a), Int8(b)) => Ok(a.cmp(&(*b as i64))),
            (Int64(a), Int16(b)) => Ok(a.cmp(&(*b as i64))),
            (Int64(a), Int32(b)) => Ok(a.cmp(&(*b as i64))),
            (Float32(a), Float64(b)) => Ok(a.partial_cmp(&(*b as f32)).unwrap_or(Ordering::Equal)),
            (Float64(a), Float32(b)) => Ok(a.partial_cmp(&(*b as f64)).unwrap_or(Ordering::Equal)),
            (Float64(a), Int8(b)) => Ok(a.partial_cmp(&(*b as f64)).unwrap_or(Ordering::Equal)),
            (Float64(a), Int16(b)) => Ok(a.partial_cmp(&(*b as f64)).unwrap_or(Ordering::Equal)),
            (Float64(a), Int32(b)) => Ok(a.partial_cmp(&(*b as f64)).unwrap_or(Ordering::Equal)),
            (Float64(a), Int64(b)) => Ok(a.partial_cmp(&(*b as f64)).unwrap_or(Ordering::Equal)),
            (Float32(a), Int8(b)) => Ok(a.partial_cmp(&(*b as f32)).unwrap_or(Ordering::Equal)),
            (Float32(a), Int16(b)) => Ok(a.partial_cmp(&(*b as f32)).unwrap_or(Ordering::Equal)),
            (Float32(a), Int32(b)) => Ok(a.partial_cmp(&(*b as f32)).unwrap_or(Ordering::Equal)),
            (Float32(a), Int64(b)) => Ok(a.partial_cmp(&(*b as f32)).unwrap_or(Ordering::Equal)),
            (Int8(a), Float64(b)) => Ok((*a as f64).partial_cmp(b).unwrap_or(Ordering::Equal)),
            (Int16(a), Float64(b)) => Ok((*a as f64).partial_cmp(b).unwrap_or(Ordering::Equal)),
            (Int32(a), Float64(b)) => Ok((*a as f64).partial_cmp(b).unwrap_or(Ordering::Equal)),
            (Int64(a), Float64(b)) => Ok((*a as f64).partial_cmp(b).unwrap_or(Ordering::Equal)),
            (Int8(a), Float32(b)) => Ok((*a as f32).partial_cmp(b).unwrap_or(Ordering::Equal)),
            (Int16(a), Float32(b)) => Ok((*a as f32).partial_cmp(b).unwrap_or(Ordering::Equal)),
            (Int32(a), Float32(b)) => Ok((*a as f32).partial_cmp(b).unwrap_or(Ordering::Equal)),
            (Int64(a), Float32(b)) => Ok((*a as f32).partial_cmp(b).unwrap_or(Ordering::Equal)),
            _ => Err(crate::dql_err!(
                ErrorCode::TypeError,
                "scalar::compare",
                "incompatible types for comparison"
            )),
        }
    }
}

pub type Row = Vec<ScalarValue>;
