use crate::{
    catalog::ColumnSchema,
    dql_err,
    error::{DqlResult, ErrorCode},
    types::{DataType, Row, ScalarValue},
};

pub const MVCC_HEADER_SIZE: usize = 24;

/// Top bit of `cmin`: when set, bytes `24..26` store `encoded_col_count: u16 LE`
/// followed by `ceil(encoded_col_count / 8)` NULL bitmap bytes and column payloads.
/// Enables O(1) `ALTER TABLE ADD COLUMN` without rewriting existing heap pages!
pub const TUPLE_FLAG_SCHEMA_V2: u32 = 0x8000_0000;
/// Second top bit of `cmin`: when set, bytes `24..32` store an 8-byte overflow pointer
/// `[first_overflow_page_id: u32 LE, total_payload_len: u32 LE]` pointing to a linked chain
/// of `PageType::Overflow` pages holding the full encoded tuple payload (after the 24-byte MVCC header).
pub const TUPLE_FLAG_OVERFLOW: u32 = 0x4000_0000;
/// Mask for the logical 30-bit `cmin` command ID (up to ~1 billion commands per txn).
pub const CMD_ID_MASK: u32 = 0x3FFF_FFFF;
/// Inline stub size for overflow tuples: 24-byte MVCC header + 4-byte page_id + 4-byte payload_len.
pub const OVERFLOW_STUB_SIZE: usize = MVCC_HEADER_SIZE + 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TupleHeader {
    pub xmin: u64,
    pub xmax: u64,
    pub cmin: u32,
    pub cmax: u32,
}

#[derive(Debug, Clone)]
pub struct RecordSchema {
    pub columns: Vec<ColumnSchema>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecordVersion {
    pub xmin: u64,
    pub xmax: u64,
    pub cmin: u32,
    pub cmax: u32,
    pub values: Row,
}

impl RecordVersion {
    pub fn new(xmin: u64, cmin: u32, values: Row) -> Self {
        Self {
            xmin,
            xmax: 0,
            cmin,
            cmax: 0,
            values,
        }
    }

    #[inline]
    pub fn header(&self) -> TupleHeader {
        TupleHeader {
            xmin: self.xmin,
            xmax: self.xmax,
            cmin: self.cmin,
            cmax: self.cmax,
        }
    }
}

impl RecordSchema {
    pub fn new(columns: Vec<ColumnSchema>) -> Self {
        Self { columns }
    }

    #[inline]
    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    /// Extract raw `cmin` word including tuple format flags.
    #[inline]
    pub fn raw_cmin_word(bytes: &[u8]) -> Option<u32> {
        if bytes.len() < MVCC_HEADER_SIZE {
            return None;
        }
        Some(u32::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19],
        ]))
    }

    /// Returns `true` if the tuple uses v2 self-describing column-count encoding.
    #[inline]
    pub fn is_schema_v2(bytes: &[u8]) -> bool {
        Self::raw_cmin_word(bytes)
            .map(|w| (w & TUPLE_FLAG_SCHEMA_V2) != 0)
            .unwrap_or(false)
    }

    /// If `bytes` is an overflow stub tuple, returns `Some((first_overflow_page_id, total_payload_len))`.
    #[inline]
    pub fn overflow_stub_info(bytes: &[u8]) -> Option<(u32, u32)> {
        let raw_cmin = Self::raw_cmin_word(bytes)?;
        if (raw_cmin & TUPLE_FLAG_OVERFLOW) == 0 || bytes.len() < OVERFLOW_STUB_SIZE {
            return None;
        }
        let first_page = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let payload_len = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        Some((first_page, payload_len))
    }

    /// Build a 32-byte inline overflow stub carrying the original 24-byte MVCC header
    /// (with `TUPLE_FLAG_OVERFLOW` set in `cmin`) plus `(first_overflow_page_id, total_payload_len)`.
    pub fn encode_overflow_stub(
        full_encoded: &[u8],
        first_overflow_page_id: u32,
        payload_len: u32,
    ) -> Vec<u8> {
        let mut stub = Vec::with_capacity(OVERFLOW_STUB_SIZE);
        stub.extend_from_slice(&full_encoded[..MVCC_HEADER_SIZE]);
        let raw_cmin = u32::from_le_bytes([stub[16], stub[17], stub[18], stub[19]]);
        stub[16..20].copy_from_slice(&(raw_cmin | TUPLE_FLAG_OVERFLOW).to_le_bytes());
        stub.extend_from_slice(&first_overflow_page_id.to_le_bytes());
        stub.extend_from_slice(&payload_len.to_le_bytes());
        stub
    }

    /// Reassemble a materialized full tuple from an inline overflow stub and the reassembled payload bytes.
    pub fn materialize_from_overflow(stub: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(MVCC_HEADER_SIZE + payload.len());
        out.extend_from_slice(&stub[..MVCC_HEADER_SIZE]);
        let raw_cmin = u32::from_le_bytes([out[16], out[17], out[18], out[19]]);
        out[16..20].copy_from_slice(&(raw_cmin & !TUPLE_FLAG_OVERFLOW).to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    /// O(1) zero-allocation MVCC header decode so invisible tuples are skipped before decoding any column payload.
    #[inline]
    pub fn decode_header(bytes: &[u8]) -> DqlResult<TupleHeader> {
        if bytes.len() < MVCC_HEADER_SIZE {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "record_schema::decode_header",
                "record shorter than MVCC header ({} < {})",
                bytes.len(),
                MVCC_HEADER_SIZE
            ));
        }
        let raw_cmin = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        Ok(TupleHeader {
            xmin: u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]),
            xmax: u64::from_le_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]),
            cmin: raw_cmin & CMD_ID_MASK,
            cmax: u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
        })
    }

    /// Resolve `(encoded_col_count, bitmap_start, payload_start)` for either v2 or legacy v1 tuples.
    #[inline]
    fn payload_layout(columns_len: usize, bytes: &[u8]) -> DqlResult<(usize, usize, usize)> {
        if bytes.len() < MVCC_HEADER_SIZE {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "record_schema::decode",
                "record shorter than MVCC header"
            ));
        }
        let raw_cmin = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        if (raw_cmin & TUPLE_FLAG_SCHEMA_V2) != 0 {
            if bytes.len() < MVCC_HEADER_SIZE + 2 {
                return Err(dql_err!(
                    ErrorCode::StorageError,
                    "record_schema::decode",
                    "v2 record truncated before column count"
                ));
            }
            let encoded_cols = u16::from_le_bytes([bytes[24], bytes[25]]) as usize;
            let bitmap_start = MVCC_HEADER_SIZE + 2;
            let null_bitmap_len = encoded_cols.div_ceil(8);
            let payload_start = bitmap_start + null_bitmap_len;
            if bytes.len() < payload_start {
                return Err(dql_err!(
                    ErrorCode::StorageError,
                    "record_schema::decode",
                    "v2 record truncated before NULL bitmap"
                ));
            }
            Ok((encoded_cols.min(columns_len), bitmap_start, payload_start))
        } else {
            let bitmap_start = MVCC_HEADER_SIZE;
            let null_bitmap_len = columns_len.div_ceil(8);
            let payload_start = bitmap_start + null_bitmap_len;
            if bytes.len() < payload_start {
                return Err(dql_err!(
                    ErrorCode::StorageError,
                    "record_schema::decode",
                    "record truncated before NULL bitmap"
                ));
            }
            Ok((columns_len, bitmap_start, payload_start))
        }
    }

    pub fn encode(&self, version: &RecordVersion) -> DqlResult<Vec<u8>> {
        let mut buf = Vec::with_capacity(MVCC_HEADER_SIZE + 2 + self.columns.len() * 8 + 16);
        self.encode_into(version, &mut buf)?;
        Ok(buf)
    }

    pub fn encode_into(&self, version: &RecordVersion, bytes: &mut Vec<u8>) -> DqlResult<()> {
        if version.values.len() != self.columns.len() {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "record_schema::encode",
                "expected {} values, got {}",
                self.columns.len(),
                version.values.len()
            ));
        }
        bytes.clear();
        let encoded_cols = self.columns.len();
        let null_bitmap_len = encoded_cols.div_ceil(8);
        let flagged_cmin = (version.cmin & CMD_ID_MASK) | TUPLE_FLAG_SCHEMA_V2;
        bytes.extend_from_slice(&version.xmin.to_le_bytes());
        bytes.extend_from_slice(&version.xmax.to_le_bytes());
        bytes.extend_from_slice(&flagged_cmin.to_le_bytes());
        bytes.extend_from_slice(&version.cmax.to_le_bytes());
        bytes.extend_from_slice(&(encoded_cols as u16).to_le_bytes());
        let bitmap_pos = bytes.len();
        bytes.resize(bitmap_pos + null_bitmap_len, 0);
        for (idx, (column, value)) in self.columns.iter().zip(&version.values).enumerate() {
            if value.is_null() {
                bytes[bitmap_pos + idx / 8] |= 1 << (idx % 8);
                continue;
            }
            encode_value(column, value, bytes)?;
        }
        Ok(())
    }

    pub fn decode(&self, bytes: &[u8]) -> DqlResult<RecordVersion> {
        let header = Self::decode_header(bytes)?;
        let (encoded_cols, bitmap_start, payload_start) =
            Self::payload_layout(self.columns.len(), bytes)?;
        let bitmap = &bytes[bitmap_start..payload_start];
        let mut cursor = payload_start;
        let mut values = Vec::with_capacity(self.columns.len());
        for (idx, column) in self.columns.iter().enumerate() {
            if idx >= encoded_cols {
                values.push(column.missing_default.clone().unwrap_or(ScalarValue::Null));
                continue;
            }
            let is_null = (bitmap[idx / 8] >> (idx % 8)) & 1 == 1;
            if is_null {
                values.push(ScalarValue::Null);
            } else {
                let (value, consumed) = decode_value(&column.data_type, &bytes[cursor..])?;
                cursor += consumed;
                values.push(value);
            }
        }
        Ok(RecordVersion {
            xmin: header.xmin,
            xmax: header.xmax,
            cmin: header.cmin,
            cmax: header.cmax,
            values,
        })
    }

    /// Selective column decode: skips unrequested columns without allocating Strings/Vecs for them.
    pub fn decode_projected(
        &self,
        bytes: &[u8],
        projection: &[usize],
    ) -> DqlResult<Vec<ScalarValue>> {
        let (encoded_cols, bitmap_start, payload_start) =
            Self::payload_layout(self.columns.len(), bytes)?;
        let max_needed = projection.iter().copied().max().unwrap_or(0);
        if !projection.is_empty() && max_needed >= self.columns.len() {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "record_schema::decode_projected",
                "column index {} out of range",
                max_needed
            ));
        }
        let mut needed = vec![false; self.columns.len()];
        for &idx in projection {
            needed[idx] = true;
        }
        let bitmap = &bytes[bitmap_start..payload_start];
        let mut cursor = payload_start;
        let mut decoded_slots: Vec<Option<ScalarValue>> = vec![None; self.columns.len()];

        for (idx, column) in self.columns.iter().enumerate() {
            if !projection.is_empty() && idx > max_needed {
                break;
            }
            if idx >= encoded_cols {
                if needed[idx] {
                    decoded_slots[idx] =
                        Some(column.missing_default.clone().unwrap_or(ScalarValue::Null));
                }
                continue;
            }
            let is_null = (bitmap[idx / 8] >> (idx % 8)) & 1 == 1;
            if is_null {
                if needed[idx] {
                    decoded_slots[idx] = Some(ScalarValue::Null);
                }
            } else if needed[idx] {
                let (val, consumed) = decode_value(&column.data_type, &bytes[cursor..])?;
                cursor += consumed;
                decoded_slots[idx] = Some(val);
            } else {
                let skipped = skip_value(&column.data_type, &bytes[cursor..])?;
                cursor += skipped;
            }
        }

        let mut out = Vec::with_capacity(projection.len());
        for &idx in projection {
            out.push(decoded_slots[idx].clone().unwrap_or(ScalarValue::Null));
        }
        Ok(out)
    }

    /// Zero-allocation columnar decode directly from raw tuple bytes into `ColumnVector`s.
    /// Avoids intermediate `RecordVersion` / `Vec<ScalarValue>` allocations on hot OLAP scans!
    pub fn decode_into_columns(
        &self,
        bytes: &[u8],
        cols: &mut [crate::execution::ColumnVector],
    ) -> DqlResult<()> {
        let (encoded_cols, bitmap_start, payload_start) =
            Self::payload_layout(self.columns.len(), bytes)?;
        let bitmap = &bytes[bitmap_start..payload_start];
        let mut cursor = payload_start;

        for (idx, (column, col_vec)) in self.columns.iter().zip(cols.iter_mut()).enumerate() {
            if idx >= encoded_cols {
                col_vec.push_scalar(column.missing_default.clone().unwrap_or(ScalarValue::Null));
                continue;
            }
            let is_null = (bitmap[idx / 8] >> (idx % 8)) & 1 == 1;
            if is_null {
                col_vec.push_scalar(ScalarValue::Null);
                continue;
            }
            cursor += decode_single_into_col(&column.data_type, &bytes[cursor..], col_vec)?;
        }
        Ok(())
    }

    /// Zero-allocation projected columnar decode directly from raw tuple bytes into `ColumnVector`s.
    /// Unneeded columns are skipped in O(1) without allocating `String`/`Vec` payloads, and decoding
    /// stops immediately once the highest projected column ordinal has been decoded!
    pub fn decode_projected_into_columns(
        &self,
        bytes: &[u8],
        projection: &[usize],
        cols: &mut [crate::execution::ColumnVector],
    ) -> DqlResult<()> {
        Self::decode_projected_cols(&self.columns, bytes, projection, cols)
    }

    /// Zero-clone static variant taking `&[ColumnSchema]` directly (avoids cloning `TableSchema::columns`
    /// on hot OLTP `IndexScan` point lookups!).
    pub fn decode_projected_cols(
        columns: &[ColumnSchema],
        bytes: &[u8],
        projection: &[usize],
        cols: &mut [crate::execution::ColumnVector],
    ) -> DqlResult<()> {
        if projection.is_empty() {
            return Ok(());
        }
        let (encoded_cols, bitmap_start, payload_start) =
            Self::payload_layout(columns.len(), bytes)?;
        // Fast path: full sequential projection `0..columns.len()`.
        if projection.len() == columns.len() && projection.iter().enumerate().all(|(i, &p)| i == p)
        {
            let bitmap = &bytes[bitmap_start..payload_start];
            let mut cursor = payload_start;
            for (idx, (column, col_vec)) in columns.iter().zip(cols.iter_mut()).enumerate() {
                if idx >= encoded_cols {
                    col_vec
                        .push_scalar(column.missing_default.clone().unwrap_or(ScalarValue::Null));
                    continue;
                }
                let is_null = (bitmap[idx / 8] >> (idx % 8)) & 1 == 1;
                if is_null {
                    col_vec.push_scalar(ScalarValue::Null);
                    continue;
                }
                cursor += decode_single_into_col(&column.data_type, &bytes[cursor..], col_vec)?;
            }
            return Ok(());
        }
        // Fast path: strictly increasing column ordinals (guaranteed by projection pruning).
        if projection.windows(2).all(|w| w[0] < w[1]) {
            let max_needed = *projection.last().unwrap();
            if max_needed >= columns.len() {
                return Err(dql_err!(
                    ErrorCode::StorageError,
                    "record_schema::decode_projected_cols",
                    "column index {} out of range",
                    max_needed
                ));
            }
            let bitmap = &bytes[bitmap_start..payload_start];
            let mut cursor = payload_start;
            let mut proj_pos = 0usize;

            for (idx, column) in columns.iter().enumerate() {
                if idx > max_needed {
                    break;
                }
                if idx >= encoded_cols {
                    if projection[proj_pos] == idx {
                        cols[proj_pos].push_scalar(
                            column.missing_default.clone().unwrap_or(ScalarValue::Null),
                        );
                        proj_pos += 1;
                    }
                    continue;
                }
                let is_null = (bitmap[idx / 8] >> (idx % 8)) & 1 == 1;
                if projection[proj_pos] == idx {
                    if is_null {
                        cols[proj_pos].push_scalar(ScalarValue::Null);
                    } else {
                        cursor += decode_single_into_col(
                            &column.data_type,
                            &bytes[cursor..],
                            &mut cols[proj_pos],
                        )?;
                    }
                    proj_pos += 1;
                } else if !is_null {
                    cursor += skip_value(&column.data_type, &bytes[cursor..])?;
                }
            }
            return Ok(());
        }
        // Fallback for unsorted or duplicated column projections.
        let schema = RecordSchema::new(columns.to_vec());
        let vals = schema.decode_projected(bytes, projection)?;
        for (col_vec, val) in cols.iter_mut().zip(vals) {
            col_vec.push_scalar(val);
        }
        Ok(())
    }
}

#[inline]
fn decode_single_into_col(
    data_type: &DataType,
    slice: &[u8],
    col_vec: &mut crate::execution::ColumnVector,
) -> DqlResult<usize> {
    use crate::execution::ColumnVector;
    match (data_type, col_vec) {
        (DataType::Int32, ColumnVector::Int32 { values, valid }) => {
            check_len(slice, 4)?;
            values.push(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]));
            valid.push(true);
            Ok(4)
        }
        (DataType::Int64, ColumnVector::Int64 { values, valid }) => {
            check_len(slice, 8)?;
            values.push(i64::from_le_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ]));
            valid.push(true);
            Ok(8)
        }
        (DataType::Float64, ColumnVector::Float64 { values, valid }) => {
            check_len(slice, 8)?;
            values.push(f64::from_bits(u64::from_le_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ])));
            valid.push(true);
            Ok(8)
        }
        (DataType::Float32, ColumnVector::Float32 { values, valid }) => {
            check_len(slice, 4)?;
            values.push(f32::from_bits(u32::from_le_bytes([
                slice[0], slice[1], slice[2], slice[3],
            ])));
            valid.push(true);
            Ok(4)
        }
        (
            DataType::Decimal(_, _),
            ColumnVector::Decimal {
                mantissas,
                scales,
                valid,
            },
        ) => {
            check_len(slice, 17)?;
            let m = i128::from_le_bytes(slice[0..16].try_into().unwrap());
            mantissas.push(m);
            scales.push(slice[16]);
            valid.push(true);
            Ok(17)
        }
        (DataType::Bool, ColumnVector::Bool { values, valid }) => {
            check_len(slice, 1)?;
            values.push(slice[0] != 0);
            valid.push(true);
            Ok(1)
        }
        (DataType::Int16, ColumnVector::Int16 { values, valid }) => {
            check_len(slice, 2)?;
            values.push(i16::from_le_bytes([slice[0], slice[1]]));
            valid.push(true);
            Ok(2)
        }
        (DataType::Int8, ColumnVector::Int8 { values, valid }) => {
            check_len(slice, 1)?;
            values.push(slice[0] as i8);
            valid.push(true);
            Ok(1)
        }
        (DataType::Text, ColumnVector::Text { values, valid }) => {
            check_len(slice, 4)?;
            let len = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as usize;
            check_len(slice, 4 + len)?;
            let s = std::str::from_utf8(&slice[4..4 + len])
                .map_err(|_| {
                    dql_err!(
                        ErrorCode::StorageError,
                        "record_schema::decode_into_columns",
                        "invalid utf-8"
                    )
                })?
                .to_owned();
            values.push(s);
            valid.push(true);
            Ok(4 + len)
        }
        (dt, target) => {
            let (val, consumed) = decode_value(dt, slice)?;
            target.push_scalar(val);
            Ok(consumed)
        }
    }
}

impl RecordSchema {
    pub fn patch_xmax(bytes: &mut [u8], xmax: u64, cmax: u32) -> DqlResult<()> {
        if bytes.len() < MVCC_HEADER_SIZE {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "record_schema::patch_xmax",
                "record too short"
            ));
        }
        bytes[8..16].copy_from_slice(&xmax.to_le_bytes());
        bytes[20..24].copy_from_slice(&cmax.to_le_bytes());
        Ok(())
    }
}

fn encode_value(column: &ColumnSchema, value: &ScalarValue, out: &mut Vec<u8>) -> DqlResult<()> {
    match (&column.data_type, value) {
        (DataType::Int8, ScalarValue::Int8(v)) => out.push(*v as u8),
        (DataType::Int16, ScalarValue::Int16(v)) => out.extend_from_slice(&v.to_le_bytes()),
        (DataType::Int32, ScalarValue::Int32(v)) => out.extend_from_slice(&v.to_le_bytes()),
        (DataType::Int64, ScalarValue::Int64(v)) => out.extend_from_slice(&v.to_le_bytes()),
        (DataType::Float32, ScalarValue::Float32(v)) => {
            out.extend_from_slice(&v.to_bits().to_le_bytes())
        }
        (DataType::Float64, ScalarValue::Float64(v)) => {
            out.extend_from_slice(&v.to_bits().to_le_bytes())
        }
        (DataType::Decimal(_, _), ScalarValue::Decimal(m, s)) => {
            out.extend_from_slice(&m.to_le_bytes());
            out.push(*s);
        }
        (DataType::Bool, ScalarValue::Bool(v)) => out.push(u8::from(*v)),
        (DataType::Text, ScalarValue::Text(v)) => {
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            out.extend_from_slice(v.as_bytes());
        }
        (DataType::Bytes, ScalarValue::Bytes(v)) => {
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            out.extend_from_slice(v);
        }
        (DataType::Date, ScalarValue::Date(v)) => out.extend_from_slice(&v.to_le_bytes()),
        (DataType::Timestamp, ScalarValue::Timestamp(v)) => out.extend_from_slice(&v.to_le_bytes()),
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
            out.extend_from_slice(&(values.len() as u32).to_le_bytes());
            for value in values {
                out.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
        (_, ScalarValue::Null) => {}
        _ => {
            return Err(dql_err!(
                ErrorCode::TypeError,
                "record_schema::encode",
                "value {:?} does not match column {} ({:?})",
                value.data_type(),
                column.name,
                column.data_type
            ));
        }
    }
    Ok(())
}

#[inline]
fn check_len(bytes: &[u8], need: usize) -> DqlResult<()> {
    if bytes.len() < need {
        return Err(dql_err!(
            ErrorCode::StorageError,
            "record_schema::decode",
            "truncated record payload (need {} bytes, have {})",
            need,
            bytes.len()
        ));
    }
    Ok(())
}

fn skip_value(data_type: &DataType, bytes: &[u8]) -> DqlResult<usize> {
    match data_type {
        DataType::Int8 | DataType::Bool => {
            check_len(bytes, 1)?;
            Ok(1)
        }
        DataType::Int16 => {
            check_len(bytes, 2)?;
            Ok(2)
        }
        DataType::Int32 | DataType::Float32 | DataType::Date => {
            check_len(bytes, 4)?;
            Ok(4)
        }
        DataType::Int64 | DataType::Float64 | DataType::Timestamp => {
            check_len(bytes, 8)?;
            Ok(8)
        }
        DataType::Uuid => {
            check_len(bytes, 16)?;
            Ok(16)
        }
        DataType::Decimal(_, _) => {
            check_len(bytes, 17)?;
            Ok(17)
        }
        DataType::Text | DataType::Bytes => {
            check_len(bytes, 4)?;
            let len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
            check_len(bytes, 4 + len)?;
            Ok(4 + len)
        }
        DataType::Vector(_) => {
            check_len(bytes, 4)?;
            let dim = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
            let total = 4 + dim.saturating_mul(4);
            check_len(bytes, total)?;
            Ok(total)
        }
    }
}

fn decode_value(data_type: &DataType, bytes: &[u8]) -> DqlResult<(ScalarValue, usize)> {
    match data_type {
        DataType::Int8 => {
            check_len(bytes, 1)?;
            Ok((ScalarValue::Int8(bytes[0] as i8), 1))
        }
        DataType::Int16 => {
            check_len(bytes, 2)?;
            Ok((
                ScalarValue::Int16(i16::from_le_bytes([bytes[0], bytes[1]])),
                2,
            ))
        }
        DataType::Int32 => {
            check_len(bytes, 4)?;
            Ok((
                ScalarValue::Int32(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
                4,
            ))
        }
        DataType::Int64 => {
            check_len(bytes, 8)?;
            Ok((
                ScalarValue::Int64(i64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ])),
                8,
            ))
        }
        DataType::Float32 => {
            check_len(bytes, 4)?;
            Ok((
                ScalarValue::Float32(f32::from_bits(u32::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3],
                ]))),
                4,
            ))
        }
        DataType::Float64 => {
            check_len(bytes, 8)?;
            Ok((
                ScalarValue::Float64(f64::from_bits(u64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]))),
                8,
            ))
        }
        DataType::Decimal(_, _) => {
            check_len(bytes, 17)?;
            let m = i128::from_le_bytes(bytes[0..16].try_into().unwrap());
            Ok((ScalarValue::Decimal(m, bytes[16]), 17))
        }
        DataType::Bool => {
            check_len(bytes, 1)?;
            Ok((ScalarValue::Bool(bytes[0] != 0), 1))
        }
        DataType::Text => {
            check_len(bytes, 4)?;
            let len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
            check_len(bytes, 4 + len)?;
            let text = std::str::from_utf8(&bytes[4..4 + len])
                .map_err(|_| {
                    dql_err!(
                        ErrorCode::StorageError,
                        "record_schema::decode",
                        "invalid utf-8 text"
                    )
                })?
                .to_owned();
            Ok((ScalarValue::Text(text), 4 + len))
        }
        DataType::Bytes => {
            check_len(bytes, 4)?;
            let len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
            check_len(bytes, 4 + len)?;
            Ok((ScalarValue::Bytes(bytes[4..4 + len].to_vec()), 4 + len))
        }
        DataType::Date => {
            check_len(bytes, 4)?;
            Ok((
                ScalarValue::Date(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
                4,
            ))
        }
        DataType::Timestamp => {
            check_len(bytes, 8)?;
            Ok((
                ScalarValue::Timestamp(i64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ])),
                8,
            ))
        }
        DataType::Uuid => {
            check_len(bytes, 16)?;
            let mut u = [0u8; 16];
            u.copy_from_slice(&bytes[0..16]);
            Ok((ScalarValue::Uuid(u), 16))
        }
        DataType::Vector(_) => {
            check_len(bytes, 4)?;
            let dim = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
            let total = 4 + dim.saturating_mul(4);
            check_len(bytes, total)?;
            let mut values = Vec::with_capacity(dim);
            let mut offset = 4;
            for _ in 0..dim {
                values.push(f32::from_bits(u32::from_le_bytes([
                    bytes[offset],
                    bytes[offset + 1],
                    bytes[offset + 2],
                    bytes[offset + 3],
                ])));
                offset += 4;
            }
            Ok((ScalarValue::Vector(values), offset))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_schema() -> RecordSchema {
        RecordSchema::new(vec![
            ColumnSchema {
                column_id: 1,
                name: "id".to_string(),
                data_type: DataType::Int32,
                nullable: false,
                default_value: None,
                ordinal_pos: 1,
                is_primary_key: true,
                is_unique: true,
                is_serial: false,
                check_expr: None,
                missing_default: None,
                max_len: None,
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
                is_serial: false,
                check_expr: None,
                missing_default: None,
                max_len: None,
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
                is_serial: false,
                check_expr: None,
                missing_default: None,
                max_len: None,
            },
        ])
    }

    #[test]
    fn encodes_decodes_projects_and_rejects_truncated() {
        let schema = test_schema();
        let version = RecordVersion {
            xmin: 10,
            xmax: 0,
            cmin: 1,
            cmax: 0,
            values: vec![
                ScalarValue::Int32(7),
                ScalarValue::Text("hello 🚀".to_string()),
                ScalarValue::Vector(vec![0.5, 1.5]),
            ],
        };
        let encoded = schema.encode(&version).unwrap();
        let decoded = schema.decode(&encoded).unwrap();
        assert_eq!(decoded, version);

        // Selective projection skips the text allocation.
        let projected = schema.decode_projected(&encoded, &[2, 0]).unwrap();
        assert_eq!(
            projected,
            vec![ScalarValue::Vector(vec![0.5, 1.5]), ScalarValue::Int32(7)]
        );

        // Truncated record returns Err instead of panicking.
        assert!(schema.decode(&encoded[..encoded.len() - 3]).is_err());
    }
}
