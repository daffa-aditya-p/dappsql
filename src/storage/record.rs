use crate::{
    catalog::ColumnSchema,
    dql_err,
    error::{DqlResult, ErrorCode},
    types::{DataType, Row, ScalarValue},
};

const MVCC_HEADER_SIZE: usize = 16;

#[derive(Debug, Clone)]
pub struct RecordSchema {
    pub columns: Vec<ColumnSchema>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecordVersion {
    pub xmin: u64,
    pub xmax: u64,
    pub values: Row,
}

impl RecordSchema {
    pub fn new(columns: Vec<ColumnSchema>) -> Self {
        Self { columns }
    }

    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    pub fn encode(&self, version: &RecordVersion) -> DqlResult<Vec<u8>> {
        if version.values.len() != self.columns.len() {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "record_schema::encode",
                "expected {} values, got {}",
                self.columns.len(),
                version.values.len()
            ));
        }
        let null_bitmap_len = self.columns.len().div_ceil(8);
        let mut bytes = Vec::with_capacity(MVCC_HEADER_SIZE + null_bitmap_len + 64);
        bytes.extend_from_slice(&version.xmin.to_be_bytes());
        bytes.extend_from_slice(&version.xmax.to_be_bytes());
        let bitmap_pos = bytes.len();
        bytes.resize(bitmap_pos + null_bitmap_len, 0);
        for (idx, (column, value)) in self.columns.iter().zip(&version.values).enumerate() {
            if value.is_null() {
                bytes[bitmap_pos + idx / 8] |= 1 << (idx % 8);
                continue;
            }
            encode_value(column, value, &mut bytes)?;
        }
        Ok(bytes)
    }

    pub fn decode(&self, bytes: &[u8]) -> DqlResult<RecordVersion> {
        if bytes.len() < MVCC_HEADER_SIZE {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "record_schema::decode",
                "record too short"
            ));
        }
        let xmin = u64::from_be_bytes(bytes[0..8].try_into().unwrap());
        let xmax = u64::from_be_bytes(bytes[8..16].try_into().unwrap());
        let null_bitmap_len = self.columns.len().div_ceil(8);
        let bitmap = &bytes[16..16 + null_bitmap_len];
        let mut cursor = 16 + null_bitmap_len;
        let mut values = Vec::with_capacity(self.columns.len());
        for (idx, column) in self.columns.iter().enumerate() {
            let is_null = (bitmap[idx / 8] >> (idx % 8)) & 1 == 1;
            if is_null {
                values.push(ScalarValue::Null);
            } else {
                let (value, consumed) = decode_value(&column.data_type, &bytes[cursor..])?;
                cursor += consumed;
                values.push(value);
            }
        }
        Ok(RecordVersion { xmin, xmax, values })
    }

    pub fn patch_xmax(&self, bytes: &mut [u8], xmax: u64) -> DqlResult<()> {
        if bytes.len() < MVCC_HEADER_SIZE {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "record_schema::patch_xmax",
                "record too short"
            ));
        }
        bytes[8..16].copy_from_slice(&xmax.to_be_bytes());
        Ok(())
    }
}

fn encode_value(column: &ColumnSchema, value: &ScalarValue, out: &mut Vec<u8>) -> DqlResult<()> {
    match (&column.data_type, value) {
        (DataType::Int8, ScalarValue::Int8(v)) => out.push(*v as u8),
        (DataType::Int16, ScalarValue::Int16(v)) => out.extend_from_slice(&v.to_be_bytes()),
        (DataType::Int32, ScalarValue::Int32(v)) => out.extend_from_slice(&v.to_be_bytes()),
        (DataType::Int64, ScalarValue::Int64(v)) => out.extend_from_slice(&v.to_be_bytes()),
        (DataType::Float32, ScalarValue::Float32(v)) => {
            out.extend_from_slice(&v.to_bits().to_be_bytes())
        }
        (DataType::Float64, ScalarValue::Float64(v)) => {
            out.extend_from_slice(&v.to_bits().to_be_bytes())
        }
        (DataType::Bool, ScalarValue::Bool(v)) => out.push(u8::from(*v)),
        (DataType::Text, ScalarValue::Text(v)) => {
            out.extend_from_slice(&(v.len() as u32).to_be_bytes());
            out.extend_from_slice(v.as_bytes());
        }
        (DataType::Bytes, ScalarValue::Bytes(v)) => {
            out.extend_from_slice(&(v.len() as u32).to_be_bytes());
            out.extend_from_slice(v);
        }
        (DataType::Date, ScalarValue::Date(v)) => out.extend_from_slice(&v.to_be_bytes()),
        (DataType::Timestamp, ScalarValue::Timestamp(v)) => out.extend_from_slice(&v.to_be_bytes()),
        (DataType::Uuid, ScalarValue::Uuid(v)) => out.extend_from_slice(v),
        (DataType::Vector(expected_dim), ScalarValue::Vector(values)) => {
            if values.len() != *expected_dim {
                return Err(dql_err!(
                    ErrorCode::TypeError,
                    "record_schema::encode",
                    "vector dimension mismatch: expected {}, got {}",
                    expected_dim,
                    values.len()
                ));
            }
            out.extend_from_slice(&(values.len() as u32).to_be_bytes());
            for value in values {
                out.extend_from_slice(&value.to_bits().to_be_bytes());
            }
        }
        (_, ScalarValue::Null) => {}
        _ => {
            return Err(dql_err!(
                ErrorCode::TypeError,
                "record_schema::encode",
                "value does not match column type {}",
                column.name
            ));
        }
    }
    Ok(())
}

fn decode_value(data_type: &DataType, bytes: &[u8]) -> DqlResult<(ScalarValue, usize)> {
    match data_type {
        DataType::Int8 => Ok((ScalarValue::Int8(bytes[0] as i8), 1)),
        DataType::Int16 => Ok((
            ScalarValue::Int16(i16::from_be_bytes(bytes[0..2].try_into().unwrap())),
            2,
        )),
        DataType::Int32 => Ok((
            ScalarValue::Int32(i32::from_be_bytes(bytes[0..4].try_into().unwrap())),
            4,
        )),
        DataType::Int64 => Ok((
            ScalarValue::Int64(i64::from_be_bytes(bytes[0..8].try_into().unwrap())),
            8,
        )),
        DataType::Float32 => Ok((
            ScalarValue::Float32(f32::from_bits(u32::from_be_bytes(
                bytes[0..4].try_into().unwrap(),
            ))),
            4,
        )),
        DataType::Float64 => Ok((
            ScalarValue::Float64(f64::from_bits(u64::from_be_bytes(
                bytes[0..8].try_into().unwrap(),
            ))),
            8,
        )),
        DataType::Bool => Ok((ScalarValue::Bool(bytes[0] != 0), 1)),
        DataType::Text => {
            let len = u32::from_be_bytes(bytes[0..4].try_into().unwrap()) as usize;
            let text = String::from_utf8(bytes[4..4 + len].to_vec()).map_err(|_| {
                dql_err!(
                    ErrorCode::StorageError,
                    "record_schema::decode",
                    "invalid utf-8 text"
                )
            })?;
            Ok((ScalarValue::Text(text), 4 + len))
        }
        DataType::Bytes => {
            let len = u32::from_be_bytes(bytes[0..4].try_into().unwrap()) as usize;
            Ok((ScalarValue::Bytes(bytes[4..4 + len].to_vec()), 4 + len))
        }
        DataType::Date => Ok((
            ScalarValue::Date(i32::from_be_bytes(bytes[0..4].try_into().unwrap())),
            4,
        )),
        DataType::Timestamp => Ok((
            ScalarValue::Timestamp(i64::from_be_bytes(bytes[0..8].try_into().unwrap())),
            8,
        )),
        DataType::Uuid => Ok((ScalarValue::Uuid(bytes[0..16].try_into().unwrap()), 16)),
        DataType::Vector(_) => {
            let dim = u32::from_be_bytes(bytes[0..4].try_into().unwrap()) as usize;
            let mut values = Vec::with_capacity(dim);
            let mut offset = 4;
            for _ in 0..dim {
                values.push(f32::from_bits(u32::from_be_bytes(
                    bytes[offset..offset + 4].try_into().unwrap(),
                )));
                offset += 4;
            }
            Ok((ScalarValue::Vector(values), offset))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_and_decodes_record_with_nulls_and_vector() {
        let schema = RecordSchema::new(vec![
            ColumnSchema {
                column_id: 1,
                name: "id".to_string(),
                data_type: DataType::Int32,
                nullable: false,
                default_value: None,
                ordinal_pos: 1,
                is_primary_key: true,
                is_unique: true,
            },
            ColumnSchema {
                column_id: 2,
                name: "note".to_string(),
                data_type: DataType::Text,
                nullable: true,
                default_value: None,
                ordinal_pos: 2,
                is_primary_key: false,
                is_unique: false,
            },
            ColumnSchema {
                column_id: 3,
                name: "embedding".to_string(),
                data_type: DataType::Vector(2),
                nullable: false,
                default_value: None,
                ordinal_pos: 3,
                is_primary_key: false,
                is_unique: false,
            },
        ]);
        let version = RecordVersion {
            xmin: 10,
            xmax: 0,
            values: vec![
                ScalarValue::Int32(7),
                ScalarValue::Null,
                ScalarValue::Vector(vec![0.5, 1.5]),
            ],
        };
        let encoded = schema.encode(&version).unwrap();
        let decoded = schema.decode(&encoded).unwrap();
        assert_eq!(decoded, version);
    }
}
