use std::{
    cmp::Ordering,
    collections::BinaryHeap,
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering as AtomicOrdering},
};

use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
    execution::{DataBatch, TableDataSource, chunk_rows, compare_sort_keys, eval_scalar_expr},
    planner::{BoundOrderItem, OutputColumn},
    sql::ast::SortDirection,
    types::{Row, ScalarValue},
};

static NEXT_SPILL_ID: AtomicU64 = AtomicU64::new(1);

/// RAII temporary run file that automatically deletes itself on `Drop`.
struct TempRunFile {
    path: PathBuf,
}

impl Drop for TempRunFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

struct SortRecord {
    keys: Vec<ScalarValue>,
    row: Row,
}

struct MergeHeapEntry {
    run_idx: usize,
    record: SortRecord,
    directions: Vec<(SortDirection, bool)>,
}

impl PartialEq for MergeHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for MergeHeapEntry {}
impl PartialOrd for MergeHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MergeHeapEntry {
    /// Reversed comparison so Rust's max-`BinaryHeap` acts as a min-heap yielding smallest sort key first.
    fn cmp(&self, other: &Self) -> Ordering {
        for ((a, b), &(dir, nulls_first)) in self
            .record
            .keys
            .iter()
            .zip(other.record.keys.iter())
            .zip(self.directions.iter())
        {
            let ord = a.total_cmp(b, nulls_first).unwrap_or(Ordering::Equal);
            if ord != Ordering::Equal {
                let directed = match dir {
                    SortDirection::Asc => ord,
                    SortDirection::Desc => ord.reverse(),
                };
                return directed.reverse();
            }
        }
        other.run_idx.cmp(&self.run_idx)
    }
}

/// Executes `ORDER BY` using a fast in-memory sort when buffered rows fit inside `work_mem`,
/// and automatically spills sorted runs to temporary disk files + K-way Min-Heap merge when
/// dataset memory exceeds `work_mem`.
pub(crate) fn execute_sort(
    batches: &[DataBatch],
    items: &[BoundOrderItem],
    schema: &[OutputColumn],
    source: &dyn TableDataSource,
    batch_size: usize,
    work_mem: usize,
) -> DqlResult<Vec<DataBatch>> {
    let effective_work_mem = work_mem.max(4096);
    let mut buffer: Vec<SortRecord> = Vec::new();
    let mut buffer_bytes: usize = 0;
    let mut spill_files: Vec<TempRunFile> = Vec::new();

    for batch in batches {
        if batch.is_empty() {
            continue;
        }
        let mut handle_row = |r: usize| -> DqlResult<()> {
            let mut sort_vals = Vec::with_capacity(items.len());
            for it in items {
                sort_vals.push(eval_scalar_expr(
                    &it.expr.expr,
                    batch,
                    r,
                    source,
                    batch_size,
                )?);
            }
            let row = batch.get_row(r);
            let rec_bytes = estimate_record_bytes(&sort_vals, &row);
            buffer.push(SortRecord {
                keys: sort_vals,
                row,
            });
            buffer_bytes += rec_bytes;

            if buffer_bytes >= effective_work_mem && !buffer.is_empty() {
                sort_records(&mut buffer, items)?;
                let run_file = spill_run_to_disk(&buffer)?;
                spill_files.push(run_file);
                buffer.clear();
                buffer_bytes = 0;
            }
            Ok(())
        };

        match &batch.selection {
            None => {
                for r in 0..batch.num_rows {
                    handle_row(r)?;
                }
            }
            Some(sel) => {
                for &idx in sel {
                    handle_row(idx as usize)?;
                }
            }
        }
    }

    // Fast path: everything fit inside `work_mem` -> pure in-memory sort with zero disk I/O!
    if spill_files.is_empty() {
        sort_records(&mut buffer, items)?;
        let rows: Vec<Row> = buffer.into_iter().map(|r| r.row).collect();
        return Ok(chunk_rows(schema, rows, batch_size));
    }

    // Spill any remaining tail rows as a final sorted run.
    if !buffer.is_empty() {
        sort_records(&mut buffer, items)?;
        spill_files.push(spill_run_to_disk(&buffer)?);
        buffer.clear();
    }

    // K-way Min-Heap merge across all spilled runs (bounded memory: 1 active record per run!).
    let directions: Vec<(SortDirection, bool)> =
        items.iter().map(|i| (i.direction, i.nulls_first)).collect();
    let mut readers: Vec<BufReader<File>> = Vec::with_capacity(spill_files.len());
    let mut heap: BinaryHeap<MergeHeapEntry> = BinaryHeap::with_capacity(spill_files.len());

    for (run_idx, run) in spill_files.iter().enumerate() {
        let f = File::open(&run.path).map_err(|e| {
            dql_err!(
                ErrorCode::IoError,
                "external_sort::open_run",
                "failed to open spill run {:?}: {}",
                run.path,
                e
            )
        })?;
        let mut reader = BufReader::with_capacity(64 * 1024, f);
        if let Some(rec) = read_record(&mut reader)? {
            heap.push(MergeHeapEntry {
                run_idx,
                record: rec,
                directions: directions.clone(),
            });
        }
        readers.push(reader);
    }

    let mut out_batches: Vec<DataBatch> = Vec::new();
    let mut current_chunk: Vec<Row> = Vec::with_capacity(batch_size);

    while let Some(top) = heap.pop() {
        current_chunk.push(top.record.row);
        if current_chunk.len() >= batch_size {
            out_batches.push(DataBatch::from_rows(schema, &current_chunk));
            current_chunk.clear();
        }
        if let Some(next_rec) = read_record(&mut readers[top.run_idx])? {
            heap.push(MergeHeapEntry {
                run_idx: top.run_idx,
                record: next_rec,
                directions: directions.clone(),
            });
        }
    }
    if !current_chunk.is_empty() {
        out_batches.push(DataBatch::from_rows(schema, &current_chunk));
    }

    // Close all run file handles before `TempRunFile::drop` unlinks temp files (required on Windows).
    drop(readers);
    Ok(out_batches)
}

fn sort_records(records: &mut [SortRecord], items: &[BoundOrderItem]) -> DqlResult<()> {
    let mut cmp_err: Option<crate::error::DqlError> = None;
    records.sort_by(|a, b| {
        if cmp_err.is_some() {
            return Ordering::Equal;
        }
        match compare_sort_keys(&a.keys, &b.keys, items) {
            Ok(ord) => ord,
            Err(e) => {
                cmp_err = Some(e);
                Ordering::Equal
            }
        }
    });
    if let Some(err) = cmp_err {
        return Err(err);
    }
    Ok(())
}

fn estimate_record_bytes(keys: &[ScalarValue], row: &[ScalarValue]) -> usize {
    let mut total = 64;
    for v in keys.iter().chain(row.iter()) {
        total += match v {
            ScalarValue::Text(s) => 24 + s.len(),
            ScalarValue::Bytes(b) => 24 + b.len(),
            ScalarValue::Vector(v) => 24 + v.len() * 4,
            _ => 24,
        };
    }
    total
}

fn spill_run_to_disk(records: &[SortRecord]) -> DqlResult<TempRunFile> {
    let id = NEXT_SPILL_ID.fetch_add(1, AtomicOrdering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "dappsql_sort_run_{}_{}.tmp",
        std::process::id(),
        id
    ));
    let file = File::create(&path).map_err(|e| {
        dql_err!(
            ErrorCode::IoError,
            "external_sort::spill",
            "failed to create spill file {:?}: {}",
            path,
            e
        )
    })?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    for rec in records {
        write_record(&mut writer, rec)?;
    }
    writer.flush().map_err(|e| {
        dql_err!(
            ErrorCode::IoError,
            "external_sort::flush",
            "failed to flush spill file {:?}: {}",
            path,
            e
        )
    })?;
    Ok(TempRunFile { path })
}

fn write_record<W: Write>(w: &mut W, rec: &SortRecord) -> DqlResult<()> {
    write_u32(w, rec.keys.len() as u32)?;
    for k in &rec.keys {
        write_scalar(w, k)?;
    }
    write_u32(w, rec.row.len() as u32)?;
    for v in &rec.row {
        write_scalar(w, v)?;
    }
    Ok(())
}

fn read_record<R: Read>(r: &mut R) -> DqlResult<Option<SortRecord>> {
    let mut len_buf = [0u8; 4];
    match r.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => {
            return Err(dql_err!(
                ErrorCode::IoError,
                "external_sort::read_record",
                "I/O error reading spill run: {}",
                e
            ));
        }
    }
    let key_len = u32::from_le_bytes(len_buf) as usize;
    let mut keys = Vec::with_capacity(key_len);
    for _ in 0..key_len {
        keys.push(read_scalar(r)?);
    }
    let row_len = read_u32(r)? as usize;
    let mut row = Vec::with_capacity(row_len);
    for _ in 0..row_len {
        row.push(read_scalar(r)?);
    }
    Ok(Some(SortRecord { keys, row }))
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> DqlResult<()> {
    w.write_all(&v.to_le_bytes()).map_err(|e| {
        dql_err!(
            ErrorCode::IoError,
            "external_sort::write",
            "write failed: {}",
            e
        )
    })
}

fn read_u32<R: Read>(r: &mut R) -> DqlResult<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| {
        dql_err!(
            ErrorCode::IoError,
            "external_sort::read",
            "read failed: {}",
            e
        )
    })?;
    Ok(u32::from_le_bytes(buf))
}

fn write_scalar<W: Write>(w: &mut W, val: &ScalarValue) -> DqlResult<()> {
    let io_err = |e: std::io::Error| {
        dql_err!(
            ErrorCode::IoError,
            "external_sort::write_scalar",
            "write failed: {}",
            e
        )
    };
    match val {
        ScalarValue::Null => w.write_all(&[0]).map_err(io_err)?,
        ScalarValue::Int8(v) => {
            w.write_all(&[1, *v as u8]).map_err(io_err)?;
        }
        ScalarValue::Int16(v) => {
            w.write_all(&[2]).map_err(io_err)?;
            w.write_all(&v.to_le_bytes()).map_err(io_err)?;
        }
        ScalarValue::Int32(v) => {
            w.write_all(&[3]).map_err(io_err)?;
            w.write_all(&v.to_le_bytes()).map_err(io_err)?;
        }
        ScalarValue::Int64(v) => {
            w.write_all(&[4]).map_err(io_err)?;
            w.write_all(&v.to_le_bytes()).map_err(io_err)?;
        }
        ScalarValue::Float32(v) => {
            w.write_all(&[5]).map_err(io_err)?;
            w.write_all(&v.to_bits().to_le_bytes()).map_err(io_err)?;
        }
        ScalarValue::Float64(v) => {
            w.write_all(&[6]).map_err(io_err)?;
            w.write_all(&v.to_bits().to_le_bytes()).map_err(io_err)?;
        }
        ScalarValue::Bool(v) => {
            w.write_all(&[7, u8::from(*v)]).map_err(io_err)?;
        }
        ScalarValue::Text(s) => {
            w.write_all(&[8]).map_err(io_err)?;
            write_u32(w, s.len() as u32)?;
            w.write_all(s.as_bytes()).map_err(io_err)?;
        }
        ScalarValue::Bytes(b) => {
            w.write_all(&[9]).map_err(io_err)?;
            write_u32(w, b.len() as u32)?;
            w.write_all(b).map_err(io_err)?;
        }
        ScalarValue::Date(v) => {
            w.write_all(&[10]).map_err(io_err)?;
            w.write_all(&v.to_le_bytes()).map_err(io_err)?;
        }
        ScalarValue::Timestamp(v) => {
            w.write_all(&[11]).map_err(io_err)?;
            w.write_all(&v.to_le_bytes()).map_err(io_err)?;
        }
        ScalarValue::Uuid(u) => {
            w.write_all(&[12]).map_err(io_err)?;
            w.write_all(u).map_err(io_err)?;
        }
        ScalarValue::Vector(vec) => {
            w.write_all(&[13]).map_err(io_err)?;
            write_u32(w, vec.len() as u32)?;
            for &f in vec {
                w.write_all(&f.to_bits().to_le_bytes()).map_err(io_err)?;
            }
        }
        ScalarValue::Decimal(m, s) => {
            w.write_all(&[14]).map_err(io_err)?;
            w.write_all(&m.to_le_bytes()).map_err(io_err)?;
            w.write_all(&[*s]).map_err(io_err)?;
        }
    }
    Ok(())
}

fn read_scalar<R: Read>(r: &mut R) -> DqlResult<ScalarValue> {
    let io_err = |e: std::io::Error| {
        dql_err!(
            ErrorCode::IoError,
            "external_sort::read_scalar",
            "read failed: {}",
            e
        )
    };
    let mut tag = [0u8; 1];
    r.read_exact(&mut tag).map_err(io_err)?;
    match tag[0] {
        0 => Ok(ScalarValue::Null),
        1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b).map_err(io_err)?;
            Ok(ScalarValue::Int8(b[0] as i8))
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b).map_err(io_err)?;
            Ok(ScalarValue::Int16(i16::from_le_bytes(b)))
        }
        3 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(io_err)?;
            Ok(ScalarValue::Int32(i32::from_le_bytes(b)))
        }
        4 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).map_err(io_err)?;
            Ok(ScalarValue::Int64(i64::from_le_bytes(b)))
        }
        5 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(io_err)?;
            Ok(ScalarValue::Float32(f32::from_bits(u32::from_le_bytes(b))))
        }
        6 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).map_err(io_err)?;
            Ok(ScalarValue::Float64(f64::from_bits(u64::from_le_bytes(b))))
        }
        7 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b).map_err(io_err)?;
            Ok(ScalarValue::Bool(b[0] != 0))
        }
        8 => {
            let len = read_u32(r)? as usize;
            let mut buf = vec![0u8; len];
            r.read_exact(&mut buf).map_err(io_err)?;
            let s = String::from_utf8(buf).map_err(|_| {
                dql_err!(
                    ErrorCode::IoError,
                    "external_sort::read_scalar",
                    "corrupted utf-8 in spill run"
                )
            })?;
            Ok(ScalarValue::Text(s))
        }
        9 => {
            let len = read_u32(r)? as usize;
            let mut buf = vec![0u8; len];
            r.read_exact(&mut buf).map_err(io_err)?;
            Ok(ScalarValue::Bytes(buf))
        }
        10 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(io_err)?;
            Ok(ScalarValue::Date(i32::from_le_bytes(b)))
        }
        11 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).map_err(io_err)?;
            Ok(ScalarValue::Timestamp(i64::from_le_bytes(b)))
        }
        12 => {
            let mut b = [0u8; 16];
            r.read_exact(&mut b).map_err(io_err)?;
            Ok(ScalarValue::Uuid(b))
        }
        13 => {
            let len = read_u32(r)? as usize;
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let mut b = [0u8; 4];
                r.read_exact(&mut b).map_err(io_err)?;
                out.push(f32::from_bits(u32::from_le_bytes(b)));
            }
            Ok(ScalarValue::Vector(out))
        }
        14 => {
            let mut m = [0u8; 16];
            let mut s = [0u8; 1];
            r.read_exact(&mut m).map_err(io_err)?;
            r.read_exact(&mut s).map_err(io_err)?;
            Ok(ScalarValue::Decimal(i128::from_le_bytes(m), s[0]))
        }
        other => Err(dql_err!(
            ErrorCode::IoError,
            "external_sort::read_scalar",
            "unknown scalar tag {}",
            other
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        planner::{BoundExpr, IndexBounds, TypedExpr},
        types::DataType,
    };

    struct EmptySource;
    impl TableDataSource for EmptySource {
        fn seq_scan(&self, _: u32, _: &[usize], _: usize) -> DqlResult<Vec<DataBatch>> {
            Ok(Vec::new())
        }
        fn index_scan(
            &self,
            _: u32,
            _: &str,
            _: &IndexBounds,
            _: &[usize],
            _: usize,
        ) -> DqlResult<Vec<DataBatch>> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn external_merge_sort_spills_multiple_runs_and_merges_exact_order() {
        let schema = vec![
            OutputColumn {
                table_alias: None,
                name: "k".to_string(),
                data_type: DataType::Int64,
                nullable: false,
            },
            OutputColumn {
                table_alias: None,
                name: "v".to_string(),
                data_type: DataType::Text,
                nullable: false,
            },
        ];
        // Generate 3,000 pseudorandomly permuted rows and force heavy spilling with `work_mem = 8192` bytes!
        let n = 3_000i64;
        let rows: Vec<Row> = (0..n)
            .map(|i| {
                let k = (i * 7919) % n;
                vec![
                    ScalarValue::Int64(k),
                    ScalarValue::Text(format!("row_{:04}", k)),
                ]
            })
            .collect();
        let batch = DataBatch::from_rows(&schema, &rows);
        let items = vec![BoundOrderItem {
            expr: TypedExpr {
                expr: BoundExpr::Column(0),
                data_type: DataType::Int64,
                nullable: false,
            },
            direction: SortDirection::Asc,
            nulls_first: false,
        }];
        let out = execute_sort(&[batch], &items, &schema, &EmptySource, 512, 8192).unwrap();
        let merged: Vec<Row> = out.into_iter().flat_map(|b| b.to_rows()).collect();
        assert_eq!(merged.len(), n as usize);
        for (idx, row) in merged.iter().enumerate() {
            assert_eq!(row[0], ScalarValue::Int64(idx as i64));
        }
    }
}
