use std::{
    collections::HashMap,
    env, fs,
    io::{self, BufRead, IsTerminal, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use dappsql::{
    Database, DatabaseConfig, PgWireServer, QueryResult,
    auth::DEFAULT_ROOT_USER,
    checksum::{crc32c, crc32c_backend_name, crc32c_hw_available},
    protocol::pgwire::is_loopback_peer,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Table,
    Csv,
    Json,
}

impl OutputFormat {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "table" => Ok(Self::Table),
            "csv" => Ok(Self::Csv),
            "json" => Ok(Self::Json),
            other => Err(format!(
                "unsupported format '{}'; expected one of: table, csv, json",
                other
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Table => "table",
            Self::Csv => "csv",
            Self::Json => "json",
        }
    }
}

struct ParsedArgs {
    flags: HashMap<String, String>,
    bools: Vec<String>,
    positionals: Vec<String>,
}

impl ParsedArgs {
    fn parse(args: &[String], bool_flags: &[&str], value_flags: &[&str]) -> Result<Self, String> {
        let mut flags = HashMap::new();
        let mut bools = Vec::new();
        let mut positionals = Vec::new();
        let mut i = 0;
        let mut after_double_dash = false;

        while i < args.len() {
            let arg = &args[i];
            if after_double_dash {
                positionals.push(arg.clone());
                i += 1;
                continue;
            }
            if arg == "--" {
                after_double_dash = true;
                i += 1;
                continue;
            }
            if arg == "-" {
                positionals.push(arg.clone());
                i += 1;
                continue;
            }

            if let Some((raw_flag, inline_val)) = arg.split_once('=')
                && raw_flag.starts_with('-')
            {
                let canonical = canonical_flag(raw_flag);
                if value_flags.contains(&canonical) {
                    flags.insert(canonical.to_string(), inline_val.to_string());
                    i += 1;
                    continue;
                }
                return Err(format!("unknown option '{}'", raw_flag));
            }

            if arg.starts_with('-') {
                let canonical = canonical_flag(arg);
                if bool_flags.contains(&canonical) {
                    bools.push(canonical.to_string());
                    i += 1;
                    continue;
                }
                if value_flags.contains(&canonical) {
                    let Some(val) = args.get(i + 1) else {
                        return Err(format!("option '{}' requires a value", arg));
                    };
                    flags.insert(canonical.to_string(), val.clone());
                    i += 2;
                    continue;
                }
                return Err(format!("unknown option '{}'", arg));
            }

            positionals.push(arg.clone());
            i += 1;
        }

        Ok(Self {
            flags,
            bools,
            positionals,
        })
    }

    fn has(&self, name: &str) -> bool {
        self.bools.iter().any(|b| b == name)
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.flags.get(name).map(String::as_str)
    }

    fn get_or_env(&self, flag: &str, env_var: &str) -> Option<String> {
        if let Some(v) = self.get(flag) {
            return Some(v.to_string());
        }
        env::var(env_var).ok().filter(|v| !v.is_empty())
    }
}

fn canonical_flag(raw: &str) -> &str {
    match raw {
        "-h" => "--help",
        "-V" => "--version",
        "-d" => "--data",
        "-H" => "--host",
        "-p" => "--port",
        "-U" => "--user",
        "-f" => "--file",
        "-o" => "--out",
        "-F" => "--format",
        "-q" => "--quiet",
        other => other,
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let Some(cmd) = args.get(1).map(String::as_str) else {
        run_repl(&[]);
        return;
    };

    match cmd {
        "repl" => run_repl(&args[2..]),
        "serve" => run_serve(&args[2..]),
        "exec" => run_exec(&args[2..]),
        "init" => run_init(&args[2..]),
        "status" => run_status(&args[2..]),
        "checkpoint" => run_checkpoint(&args[2..]),
        "backup" => run_backup(&args[2..]),
        "info" => run_info(&args[2..]),
        "bench" => run_benchmarks(),
        "bench-prod" => run_prod_benchmark(&args[2..]),
        "version" | "-V" | "--version" => println!("dappsql {}", VERSION),
        "-h" | "--help" => print_usage(),
        "help" => print_subcommand_help(args.get(2).map(String::as_str)),
        other => {
            eprintln!("error: unknown command '{}'", other);
            eprintln!("run 'dappsql --help' for usage");
            std::process::exit(2);
        }
    }
}

fn print_usage() {
    println!("dappsql {}", VERSION);
    println!("Relational database engine in Rust (MVCC, ARIES WAL, B+Tree, PG wire v3)");
    println!();
    println!("USAGE:");
    println!("  dappsql <command> [options]");
    println!();
    println!("COMMANDS:");
    println!("  init         Initialize a persistent database directory");
    println!("  serve        Start the PostgreSQL wire protocol v3 TCP server");
    println!("  repl         Start an interactive SQL shell (default if no command)");
    println!("  exec         Execute SQL from an argument, file (-f), or stdin");
    println!("  status       Inspect database directory health, tables, indexes, and disk usage");
    println!("  checkpoint   Flush dirty pages, WAL, and persistent B+Tree index snapshots");
    println!("  backup       Checkpoint and copy a consistent database snapshot to a directory");
    println!("  info         Display binary version, CPU/SIMD capabilities, and defaults");
    println!("  bench        Run built-in in-memory microbenchmarks");
    println!("  bench-prod   Run 400k-row disk/memory OLTP + OLAP benchmark suite");
    println!("  version      Print version string");
    println!("  help [cmd]   Show general or subcommand help");
    println!();
    println!("ENVIRONMENT VARIABLES:");
    println!("  DAPPSQL_DATA             Default data directory (--data)");
    println!("  DAPPSQL_HOST             Default bind host (--host, default 127.0.0.1)");
    println!("  DAPPSQL_PORT             Default bind port (--port, default 5432)");
    println!("  DAPPSQL_USER             Default CLI username (-U/--user, default root)");
    println!("  DAPPSQL_PASSWORD         Password for CLI user (--password)");
    println!("  DAPPSQL_ROOT_PASSWORD    Bootstrap password for 'root' on init/serve");
    println!("  DAPPSQL_BUFFER_POOL_MB   Buffer pool size in MiB (default 128)");
    println!("  DAPPSQL_WORK_MEM_MB      Sort work memory in MiB (default 64)");
    println!("  DAPPSQL_WORKERS          Parallel scan workers (0 = auto)");
    println!("  DAPPSQL_MAX_CONNECTIONS  Max concurrent TCP clients (default 256)");
}

fn print_subcommand_help(cmd: Option<&str>) {
    match cmd {
        None => print_usage(),
        Some("init") => {
            println!("USAGE: dappsql init --data <dir> [--root-password <pw>] [--force]");
            println!();
            println!(
                "Initialize a persistent database directory with catalog, page store, and WAL."
            );
            println!("  -d, --data <dir>           Target database directory (or DAPPSQL_DATA)");
            println!(
                "      --root-password <pw>   Set initial password for 'root' (or DAPPSQL_ROOT_PASSWORD)"
            );
            println!(
                "      --force                Overwrite an existing initialized database directory"
            );
        }
        Some("serve") => {
            println!("USAGE: dappsql serve [options]");
            println!();
            println!("Start a PostgreSQL wire protocol v3 TCP server with SCRAM-SHA-256 auth.");
            println!("Handles SIGINT/SIGTERM by draining active connections and checkpointing.");
            println!();
            println!("  -H, --host <addr>           Bind address (default 127.0.0.1)");
            println!("  -p, --port <port>           TCP port (default 5432)");
            println!(
                "  -d, --data <dir>            Persistent data directory (in-memory if omitted)"
            );
            println!(
                "      --root-password <pw>    Bootstrap 'root' password if still empty (or DAPPSQL_ROOT_PASSWORD)"
            );
            println!("      --max-connections <n>   Max concurrent client threads (default 256)");
            println!("      --buffer-pool-mb <mb>   Buffer pool size in MiB (default 128)");
            println!(
                "      --work-mem-mb <mb>      External sort memory limit in MiB (default 64)"
            );
            println!("      --workers <n>           Parallel scan worker count (0 = auto)");
            println!(
                "      --page-size <bytes>     Page size: 4096|8192|16384|32768 (default 8192)"
            );
            println!("      --no-fsync              Disable WAL fdatasync on commit");
            println!("      --pid-file <path>       Write server PID to file and remove on exit");
        }
        Some("repl") => {
            println!("USAGE: dappsql repl [options]");
            println!();
            println!(
                "  -d, --data <dir>           Persistent data directory (in-memory if omitted)"
            );
            println!("  -U, --user <name>          Database username (default root)");
            println!("      --password <pw>        Password for user (or DAPPSQL_PASSWORD)");
            println!("  -F, --format <fmt>         Output format: table|csv|json (default table)");
            println!("      --buffer-pool-mb <mb>  Buffer pool size in MiB (default 128)");
            println!("      --work-mem-mb <mb>     Sort work memory in MiB (default 64)");
            println!("      --workers <n>          Parallel scan worker count (0 = auto)");
            println!("      --no-fsync             Disable WAL fdatasync on commit");
            println!();
            println!("REPL META-COMMANDS:");
            println!("  \\dt                  List user tables");
            println!("  \\di                  List indexes");
            println!("  \\du                  List database users and roles");
            println!("  \\d <table>           Describe table columns");
            println!("  \\i <file.sql>        Execute SQL statements from file");
            println!("  \\format [fmt]        Show or set output format (table|csv|json)");
            println!("  \\timing              Toggle query timing output");
            println!("  \\checkpoint          Run CHECKPOINT");
            println!("  \\status              Show current session and engine status");
            println!("  \\q                   Quit");
        }
        Some("exec") => {
            println!("USAGE: dappsql exec [<sql> | -f <file.sql>] [options]");
            println!();
            println!(
                "Execute SQL from a positional argument, file, or stdin ('-' or piped stdin)."
            );
            println!("  -f, --file <path>          Read SQL script from file");
            println!(
                "  -d, --data <dir>           Persistent data directory (in-memory if omitted)"
            );
            println!("  -U, --user <name>          Database username (default root)");
            println!("      --password <pw>        Password for user (or DAPPSQL_PASSWORD)");
            println!("  -F, --format <fmt>         Output format: table|csv|json (default table)");
            println!("  -q, --quiet                Suppress timing output on stderr");
            println!("      --buffer-pool-mb <mb>  Buffer pool size in MiB (default 128)");
            println!("      --work-mem-mb <mb>     Sort work memory in MiB (default 64)");
            println!("      --workers <n>          Parallel scan worker count (0 = auto)");
            println!("      --no-fsync             Disable WAL fdatasync on commit");
        }
        Some("status") => {
            println!("USAGE: dappsql status --data <dir> [--json]");
            println!();
            println!(
                "Open an existing database directory and report tables, indexes, and file sizes."
            );
        }
        Some("checkpoint") => {
            println!("USAGE: dappsql checkpoint --data <dir>");
            println!();
            println!("Flush dirty pages, sync WAL, and persist B+Tree index snapshots.");
        }
        Some("backup") => {
            println!("USAGE: dappsql backup --data <dir> --out <dest> [--force]");
            println!();
            println!("Checkpoint the source database and copy a consistent snapshot to <dest>.");
        }
        Some("info") => {
            println!("USAGE: dappsql info [--json]");
            println!();
            println!("Print build version, CPU/SIMD CRC32C support, and default engine settings.");
        }
        Some("bench") => {
            println!("USAGE: dappsql bench");
            println!();
            println!("Run built-in in-memory CRC32C, B+Tree, OLTP, and OLAP microbenchmarks.");
        }
        Some("bench-prod") => {
            println!(
                "USAGE: dappsql bench-prod [--users 100000] [--orders 300000] [--data <dir>] [--json]"
            );
            println!();
            println!("Run the 400k-row OLTP + OLAP + checkpoint restart benchmark.");
        }
        Some(other) => {
            eprintln!("error: unknown command '{}'", other);
            std::process::exit(2);
        }
    }
}

fn build_config(parsed: &ParsedArgs) -> Result<DatabaseConfig, String> {
    let mut cfg = DatabaseConfig::default();

    if let Some(mb_str) = parsed.get_or_env("--buffer-pool-mb", "DAPPSQL_BUFFER_POOL_MB") {
        let mb: usize = mb_str
            .parse()
            .map_err(|_| format!("invalid --buffer-pool-mb '{}'", mb_str))?;
        if mb == 0 {
            return Err("--buffer-pool-mb must be >= 1".to_string());
        }
        cfg.buffer_pool_size = mb
            .checked_mul(1024 * 1024)
            .ok_or_else(|| "buffer pool size overflow".to_string())?;
    }

    if let Some(mb_str) = parsed.get_or_env("--work-mem-mb", "DAPPSQL_WORK_MEM_MB") {
        let mb: usize = mb_str
            .parse()
            .map_err(|_| format!("invalid --work-mem-mb '{}'", mb_str))?;
        if mb == 0 {
            return Err("--work-mem-mb must be >= 1".to_string());
        }
        cfg.work_mem = mb
            .checked_mul(1024 * 1024)
            .ok_or_else(|| "work_mem size overflow".to_string())?;
    }

    if let Some(w_str) = parsed.get_or_env("--workers", "DAPPSQL_WORKERS") {
        cfg.parallel_workers = w_str
            .parse()
            .map_err(|_| format!("invalid --workers '{}'", w_str))?;
    }

    if let Some(ps_str) = parsed.get("--page-size") {
        cfg.page_size = ps_str
            .parse()
            .map_err(|_| format!("invalid --page-size '{}'", ps_str))?;
    }

    if let Some(mc_str) = parsed.get_or_env("--max-connections", "DAPPSQL_MAX_CONNECTIONS") {
        let mc: u32 = mc_str
            .parse()
            .map_err(|_| format!("invalid --max-connections '{}'", mc_str))?;
        if mc == 0 {
            return Err("--max-connections must be >= 1".to_string());
        }
        cfg.max_connections = mc;
    }

    if parsed.has("--no-fsync") {
        cfg.wal_sync_on_commit = false;
    }

    cfg.validate().map_err(|e| e.to_string())?;
    Ok(cfg)
}

fn open_db_from_parsed(parsed: &ParsedArgs) -> (Database, Option<PathBuf>) {
    let config = build_config(parsed).unwrap_or_else(|e| {
        eprintln!("error: {}", e);
        std::process::exit(2);
    });
    if let Some(dir) = parsed.get_or_env("--data", "DAPPSQL_DATA") {
        let path = PathBuf::from(&dir);
        let db = Database::open(&path, config).unwrap_or_else(|e| {
            eprintln!("error: failed to open database at '{}': {}", dir, e);
            std::process::exit(1);
        });
        (db, Some(path))
    } else {
        let db = Database::open_in_memory_with_config(config).unwrap_or_else(|e| {
            eprintln!("error: failed to initialize in-memory database: {}", e);
            std::process::exit(1);
        });
        (db, None)
    }
}

fn require_existing_data_dir(parsed: &ParsedArgs, cmd: &str) -> PathBuf {
    let Some(dir) = parsed.get_or_env("--data", "DAPPSQL_DATA") else {
        eprintln!("error: '{}' requires --data <dir> (or DAPPSQL_DATA)", cmd);
        std::process::exit(2);
    };
    let path = PathBuf::from(&dir);
    if !path.join("catalog.bin").exists() && !path.join("pages.db").exists() {
        eprintln!(
            "error: '{}' does not contain an initialized DappsQL database",
            path.display()
        );
        std::process::exit(1);
    }
    path
}

fn format_result(res: &QueryResult, fmt: OutputFormat) -> String {
    match fmt {
        OutputFormat::Table => res.format_table(),
        OutputFormat::Csv => res.format_csv(),
        OutputFormat::Json => res.format_json(),
    }
}

fn print_result(res: &QueryResult, fmt: OutputFormat) {
    let out = format_result(res, fmt);
    print!("{}", out);
    if !out.ends_with('\n') {
        println!();
    }
}

fn human_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{} B", bytes)
    }
}

fn open_authenticated_session(db: &Database, parsed: &ParsedArgs) -> dappsql::Session {
    let user = parsed
        .get_or_env("--user", "DAPPSQL_USER")
        .unwrap_or_else(|| DEFAULT_ROOT_USER.to_string());
    let password = parsed
        .get_or_env("--password", "DAPPSQL_PASSWORD")
        .unwrap_or_default();
    db.authenticate_password(&user, &password)
        .unwrap_or_else(|e| {
            eprintln!("error: {}", e);
            if password.is_empty() {
                eprintln!("hint: pass --password <pw> or set DAPPSQL_PASSWORD");
            }
            std::process::exit(1);
        })
}

fn run_init(args: &[String]) {
    let parsed = ParsedArgs::parse(
        args,
        &["--help", "--force", "--no-fsync"],
        &[
            "--data",
            "--root-password",
            "--page-size",
            "--buffer-pool-mb",
            "--work-mem-mb",
            "--workers",
        ],
    )
    .unwrap_or_else(|e| {
        eprintln!("error: {}", e);
        std::process::exit(2);
    });
    if parsed.has("--help") {
        print_subcommand_help(Some("init"));
        return;
    }

    let Some(dir) = parsed.get_or_env("--data", "DAPPSQL_DATA") else {
        eprintln!("error: 'init' requires --data <dir> (or DAPPSQL_DATA)");
        std::process::exit(2);
    };
    let path = PathBuf::from(&dir);
    let already_init = path.join("catalog.bin").exists() || path.join("pages.db").exists();
    if already_init && !parsed.has("--force") {
        eprintln!(
            "error: '{}' already contains a database (pass --force to reinitialize)",
            path.display()
        );
        std::process::exit(1);
    }

    if already_init && parsed.has("--force") {
        for f in ["catalog.bin", "pages.db", "dappsql.wal"] {
            let p = path.join(f);
            if p.exists()
                && let Err(e) = fs::remove_file(&p)
            {
                eprintln!("error: failed to remove '{}': {}", p.display(), e);
                std::process::exit(1);
            }
        }
        let idx_dir = path.join("indexes");
        if idx_dir.exists()
            && let Err(e) = fs::remove_dir_all(&idx_dir)
        {
            eprintln!("error: failed to remove '{}': {}", idx_dir.display(), e);
            std::process::exit(1);
        }
    }

    let cfg = build_config(&parsed).unwrap_or_else(|e| {
        eprintln!("error: {}", e);
        std::process::exit(2);
    });

    let db = Database::open(&path, cfg).unwrap_or_else(|e| {
        eprintln!("error: failed to initialize '{}': {}", path.display(), e);
        std::process::exit(1);
    });

    let mut root_pw_set = false;
    if let Some(root_pw) = parsed.get_or_env("--root-password", "DAPPSQL_ROOT_PASSWORD") {
        root_pw_set = db.set_root_password_if_empty(&root_pw).unwrap_or_else(|e| {
            eprintln!("error: failed to configure root password: {}", e);
            std::process::exit(1);
        });
    }

    db.checkpoint().unwrap_or_else(|e| {
        eprintln!("error: initial checkpoint failed: {}", e);
        std::process::exit(1);
    });

    println!("Initialized DappsQL database at {}", path.display());
    if root_pw_set {
        println!("Default superadmin 'root' password configured (SCRAM-SHA-256).");
    } else {
        println!(
            "Default user: 'root' (SUPERADMIN, empty password; localhost-only over TCP). Set a password with: ALTER USER root WITH PASSWORD '...';"
        );
    }
}

fn run_repl(args: &[String]) {
    let parsed = ParsedArgs::parse(
        args,
        &["--help", "--no-fsync"],
        &[
            "--data",
            "--user",
            "--password",
            "--format",
            "--buffer-pool-mb",
            "--work-mem-mb",
            "--workers",
            "--page-size",
        ],
    )
    .unwrap_or_else(|e| {
        eprintln!("error: {}", e);
        std::process::exit(2);
    });
    if parsed.has("--help") {
        print_subcommand_help(Some("repl"));
        return;
    }

    let mut fmt = match parsed.get("--format") {
        Some(f) => OutputFormat::parse(f).unwrap_or_else(|e| {
            eprintln!("error: {}", e);
            std::process::exit(2);
        }),
        None => OutputFormat::Table,
    };

    let (db, data_dir) = open_db_from_parsed(&parsed);
    let mut session = open_authenticated_session(&db, &parsed);
    let mut show_timing = true;
    let interactive = io::stdin().is_terminal();

    if interactive {
        let loc = data_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| ":memory:".to_string());
        let role_name = session
            .current_role()
            .map(|r| r.as_str())
            .unwrap_or("UNKNOWN");
        println!(
            "dappsql {} ({}, user={} [{}])",
            VERSION,
            loc,
            session.current_user(),
            role_name
        );
        println!("Type SQL ending with ';', or \\? for commands, \\q to quit.");
    }

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut buffer = String::new();

    loop {
        if interactive {
            let prompt = if buffer.is_empty() {
                if session.in_transaction() {
                    "dappsql*=# "
                } else {
                    "dappsql=# "
                }
            } else {
                "dappsql-# "
            };
            print!("{}", prompt);
            let _ = stdout.flush();
        }

        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                eprintln!("Read error: {}", e);
                break;
            }
        }
        let trimmed = line.trim();
        if buffer.is_empty() && trimmed.is_empty() {
            continue;
        }
        if buffer.is_empty() && trimmed.starts_with('\\') {
            match trimmed {
                "\\q" | "\\quit" => break,
                "\\?" | "\\help" => {
                    println!("  \\dt                  List user tables");
                    println!("  \\di                  List indexes");
                    println!("  \\du                  List database users and roles");
                    println!("  \\d <table>           Describe table columns");
                    println!("  \\i <file.sql>        Execute SQL script file");
                    println!("  \\format [fmt]        Show or switch format (table|csv|json)");
                    println!("  \\timing              Toggle execution timing");
                    println!("  \\checkpoint          Flush pages and persist index snapshots");
                    println!("  \\status              Show session and configuration info");
                    println!("  \\q                   Exit");
                }
                "\\dt" => match session.execute_one("SHOW TABLES;") {
                    Ok(res) => print_result(&res, fmt),
                    Err(e) => eprintln!("ERROR: {}", e),
                },
                "\\di" => match session.execute_one(
                    "SELECT name, table_id, index_type, is_unique, is_primary \
                     FROM dql_catalog.dql_indexes ORDER BY index_id;",
                ) {
                    Ok(res) => print_result(&res, fmt),
                    Err(e) => eprintln!("ERROR: {}", e),
                },
                "\\du" => match session.execute_one("SHOW USERS;") {
                    Ok(res) => print_result(&res, fmt),
                    Err(e) => eprintln!("ERROR: {}", e),
                },
                "\\timing" => {
                    show_timing = !show_timing;
                    println!("Timing is {}.", if show_timing { "on" } else { "off" });
                }
                "\\checkpoint" => {
                    let t0 = Instant::now();
                    match session.execute_one("CHECKPOINT;") {
                        Ok(_) => {
                            println!("CHECKPOINT ({:.2} ms)", t0.elapsed().as_secs_f64() * 1000.0)
                        }
                        Err(e) => eprintln!("ERROR: {}", e),
                    }
                }
                "\\status" => {
                    let cfg = db.config();
                    let loc = data_dir
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| ":memory:".to_string());
                    let role_name = session
                        .current_role()
                        .map(|r| r.as_str())
                        .unwrap_or("UNKNOWN");
                    println!("version:         {}", VERSION);
                    println!("storage:         {}", loc);
                    println!(
                        "user:            {} ({})",
                        session.current_user(),
                        role_name
                    );
                    println!(
                        "transaction:     {}",
                        if session.in_transaction() {
                            "open"
                        } else {
                            "idle"
                        }
                    );
                    println!("output_format:   {}", fmt.as_str());
                    println!(
                        "buffer_pool:     {}",
                        human_bytes(cfg.buffer_pool_size as u64)
                    );
                    println!("work_mem:        {}", human_bytes(cfg.work_mem as u64));
                    println!("workers:         {}", cfg.effective_workers());
                    println!("wal_sync:        {}", cfg.wal_sync_on_commit);
                }
                "\\format" => {
                    println!("Output format is '{}'.", fmt.as_str());
                }
                cmd if cmd.starts_with("\\format ") => {
                    let arg = cmd["\\format ".len()..].trim();
                    match OutputFormat::parse(arg) {
                        Ok(new_fmt) => {
                            fmt = new_fmt;
                            println!("Output format is '{}'.", fmt.as_str());
                        }
                        Err(e) => eprintln!("ERROR: {}", e),
                    }
                }
                cmd if cmd.starts_with("\\d ") => {
                    let tbl = cmd[3..].trim();
                    match session.execute_one(&format!("DESCRIBE {};", tbl)) {
                        Ok(res) => print_result(&res, fmt),
                        Err(e) => eprintln!("ERROR: {}", e),
                    }
                }
                cmd if cmd.starts_with("\\i ") => {
                    let path = cmd[3..].trim();
                    match fs::read_to_string(path) {
                        Ok(script) => {
                            let start = Instant::now();
                            match session.execute(&script) {
                                Ok(results) => {
                                    for res in results {
                                        print_result(&res, fmt);
                                    }
                                    if show_timing {
                                        println!(
                                            "Time: {:.3} ms",
                                            start.elapsed().as_secs_f64() * 1000.0
                                        );
                                    }
                                }
                                Err(e) => eprintln!("ERROR: {}", e),
                            }
                        }
                        Err(e) => eprintln!("ERROR: cannot read '{}': {}", path, e),
                    }
                }
                _ => println!("Unknown command '{}'. Type \\? for help.", trimmed),
            }
            continue;
        }

        buffer.push_str(&line);
        if buffer.trim().ends_with(';') {
            let sql = std::mem::take(&mut buffer);
            let start = Instant::now();
            match session.execute(&sql) {
                Ok(results) => {
                    for res in results {
                        print_result(&res, fmt);
                    }
                    if show_timing && interactive {
                        println!("Time: {:.3} ms", start.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                Err(e) => eprintln!("ERROR: {}", e),
            }
        }
    }

    if data_dir.is_some() && !session.in_transaction() {
        let _ = db.checkpoint();
    }
}

#[cfg(any(unix, windows))]
static SIGNAL_SHUTDOWN: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_shutdown_signal(_sig: i32) {
    SIGNAL_SHUTDOWN.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
fn install_signal_handlers() {
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    unsafe extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    SIGNAL_SHUTDOWN.store(false, Ordering::SeqCst);
    // SAFETY: `handle_shutdown_signal` only stores to a lock-free `AtomicBool` (async-signal-safe).
    unsafe {
        signal(SIGINT, handle_shutdown_signal);
        signal(SIGTERM, handle_shutdown_signal);
    }
}

#[cfg(windows)]
unsafe extern "system" fn handle_console_ctrl(ctrl_type: u32) -> i32 {
    // CTRL_C_EVENT (0), CTRL_BREAK_EVENT (1), CTRL_CLOSE_EVENT (2),
    // CTRL_LOGOFF_EVENT (5), CTRL_SHUTDOWN_EVENT (6)
    if matches!(ctrl_type, 0 | 1 | 2 | 5 | 6) {
        SIGNAL_SHUTDOWN.store(true, Ordering::SeqCst);
        1
    } else {
        0
    }
}

#[cfg(windows)]
fn install_signal_handlers() {
    type CtrlHandlerRoutine = unsafe extern "system" fn(u32) -> i32;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<CtrlHandlerRoutine>, add: i32) -> i32;
    }
    SIGNAL_SHUTDOWN.store(false, Ordering::SeqCst);
    // SAFETY: `handle_console_ctrl` only stores to a lock-free `AtomicBool` and returns 1/0.
    unsafe {
        SetConsoleCtrlHandler(Some(handle_console_ctrl), 1);
    }
}

struct PidFileGuard {
    path: Option<PathBuf>,
}

impl Drop for PidFileGuard {
    fn drop(&mut self) {
        if let Some(p) = &self.path {
            let _ = fs::remove_file(p);
        }
    }
}

fn run_serve(args: &[String]) {
    let parsed = ParsedArgs::parse(
        args,
        &["--help", "--no-fsync"],
        &[
            "--host",
            "--port",
            "--data",
            "--root-password",
            "--max-connections",
            "--buffer-pool-mb",
            "--work-mem-mb",
            "--workers",
            "--page-size",
            "--pid-file",
        ],
    )
    .unwrap_or_else(|e| {
        eprintln!("error: {}", e);
        std::process::exit(2);
    });
    if parsed.has("--help") {
        print_subcommand_help(Some("serve"));
        return;
    }

    let host = parsed
        .get_or_env("--host", "DAPPSQL_HOST")
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let port = parsed
        .get_or_env("--port", "DAPPSQL_PORT")
        .unwrap_or_else(|| "5432".to_string());
    let addr = format!("{}:{}", host, port);

    let (db, data_dir) = open_db_from_parsed(&parsed);
    if let Some(root_pw) = parsed.get_or_env("--root-password", "DAPPSQL_ROOT_PASSWORD")
        && let Err(e) = db.set_root_password_if_empty(&root_pw)
    {
        eprintln!("error: failed to configure root password: {}", e);
        std::process::exit(1);
    }
    let max_conns = db.config().max_connections;

    let _pid_guard = if let Some(pid_path) = parsed.get("--pid-file") {
        let path = PathBuf::from(pid_path);
        if let Err(e) = fs::write(&path, format!("{}\n", std::process::id())) {
            eprintln!(
                "error: failed to write pid file '{}': {}",
                path.display(),
                e
            );
            std::process::exit(1);
        }
        PidFileGuard { path: Some(path) }
    } else {
        PidFileGuard { path: None }
    };

    let server = PgWireServer::bind(&addr, db.clone(), max_conns).unwrap_or_else(|e| {
        eprintln!("error: failed to bind {}: {}", addr, e);
        std::process::exit(1);
    });

    let server_shutdown = server.shutdown_handle();
    let stop_watcher = Arc::new(AtomicBool::new(false));
    #[cfg(any(unix, windows))]
    let watcher_handle = {
        install_signal_handlers();
        let flag = Arc::clone(&server_shutdown);
        let done = Arc::clone(&stop_watcher);
        Some(thread::spawn(move || {
            while !done.load(Ordering::Acquire) {
                if SIGNAL_SHUTDOWN.load(Ordering::SeqCst) {
                    flag.store(true, Ordering::Release);
                    break;
                }
                thread::sleep(Duration::from_millis(25));
            }
        }))
    };
    #[cfg(not(any(unix, windows)))]
    let _ = &server_shutdown;

    let cfg = db.config();
    let loc = data_dir
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| ":memory:".to_string());
    let root_has_pw = db
        .lookup_user(DEFAULT_ROOT_USER)
        .ok()
        .flatten()
        .is_some_and(|u| u.password.has_password());
    let auth_summary = if root_has_pw {
        "scram-sha-256"
    } else {
        "scram-sha-256 (root: empty password, localhost-only)"
    };
    println!(
        "dappsql {} listening on {} (data={}, auth={}, buffer_pool={}, work_mem={}, workers={}, max_conns={}, fsync={}, crc32c={})",
        VERSION,
        server.local_addr(),
        loc,
        auth_summary,
        human_bytes(cfg.buffer_pool_size as u64),
        human_bytes(cfg.work_mem as u64),
        cfg.effective_workers(),
        max_conns,
        cfg.wal_sync_on_commit,
        crc32c_backend_name()
    );
    if !root_has_pw && !is_loopback_peer(server.local_addr().ip()) {
        eprintln!(
            "notice: 'root' has an empty password; remote non-loopback logins as 'root' are rejected until you run: ALTER USER root WITH PASSWORD '...';"
        );
    }

    if let Err(e) = server.serve() {
        stop_watcher.store(true, Ordering::Release);
        eprintln!("error: server error: {}", e);
        std::process::exit(1);
    }

    stop_watcher.store(true, Ordering::Release);
    #[cfg(any(unix, windows))]
    if let Some(h) = watcher_handle {
        let _ = h.join();
    }

    // Drain active client connections (up to 5s) before final checkpoint.
    let drain_deadline = Instant::now() + Duration::from_secs(5);
    while server.active_connections() > 0 && Instant::now() < drain_deadline {
        thread::sleep(Duration::from_millis(25));
    }

    if data_dir.is_some() {
        let t0 = Instant::now();
        match db.checkpoint() {
            Ok(()) => eprintln!(
                "dappsql shutdown complete (checkpoint {:.2} ms)",
                t0.elapsed().as_secs_f64() * 1000.0
            ),
            Err(e) => {
                eprintln!("error: shutdown checkpoint failed: {}", e);
                std::process::exit(1);
            }
        }
    }
}

fn run_exec(args: &[String]) {
    let parsed = ParsedArgs::parse(
        args,
        &["--help", "--quiet", "--no-fsync"],
        &[
            "--data",
            "--user",
            "--password",
            "--file",
            "--format",
            "--buffer-pool-mb",
            "--work-mem-mb",
            "--workers",
            "--page-size",
        ],
    )
    .unwrap_or_else(|e| {
        eprintln!("error: {}", e);
        std::process::exit(2);
    });
    if parsed.has("--help") {
        print_subcommand_help(Some("exec"));
        return;
    }

    let fmt = match parsed.get("--format") {
        Some(f) => OutputFormat::parse(f).unwrap_or_else(|e| {
            eprintln!("error: {}", e);
            std::process::exit(2);
        }),
        None => OutputFormat::Table,
    };
    let quiet = parsed.has("--quiet");

    let sql = if let Some(path) = parsed.get("--file") {
        fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("error: failed to read '{}': {}", path, e);
            std::process::exit(1);
        })
    } else if let Some(pos) = parsed.positionals.first() {
        if pos == "-" {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf).unwrap_or_else(|e| {
                eprintln!("error: failed to read stdin: {}", e);
                std::process::exit(1);
            });
            buf
        } else {
            pos.clone()
        }
    } else if !io::stdin().is_terminal() {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf).unwrap_or_else(|e| {
            eprintln!("error: failed to read stdin: {}", e);
            std::process::exit(1);
        });
        buf
    } else {
        eprintln!("error: provide SQL string, --file <path>, or pipe SQL via stdin");
        eprintln!("run 'dappsql help exec' for usage");
        std::process::exit(2);
    };

    let (db, _data_dir) = open_db_from_parsed(&parsed);
    let mut session = open_authenticated_session(&db, &parsed);
    let start = Instant::now();
    match session.execute(&sql) {
        Ok(results) => {
            for res in results {
                print_result(&res, fmt);
            }
            if !quiet {
                eprintln!("Time: {:.3} ms", start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        Err(e) => {
            eprintln!("ERROR: {}", e);
            std::process::exit(1);
        }
    }
}

fn dir_files_size(dir: &Path) -> (usize, u64) {
    let Ok(entries) = fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut count = 0usize;
    let mut total = 0u64;
    for entry in entries.flatten() {
        if let Ok(meta) = entry.metadata()
            && meta.is_file()
        {
            count += 1;
            total += meta.len();
        }
    }
    (count, total)
}

fn file_size_or_zero(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn run_status(args: &[String]) {
    let parsed = ParsedArgs::parse(args, &["--help", "--json"], &["--data"]).unwrap_or_else(|e| {
        eprintln!("error: {}", e);
        std::process::exit(2);
    });
    if parsed.has("--help") {
        print_subcommand_help(Some("status"));
        return;
    }

    let path = require_existing_data_dir(&parsed, "status");
    let db = Database::open(&path, DatabaseConfig::default()).unwrap_or_else(|e| {
        eprintln!("error: failed to open '{}': {}", path.display(), e);
        std::process::exit(1);
    });

    let tables = db
        .execute_one("SHOW TABLES;")
        .and_then(|r| r.into_rows())
        .map(|r| r.len())
        .unwrap_or(0);
    let indexes = db
        .execute_one("SELECT index_id FROM dql_catalog.dql_indexes;")
        .and_then(|r| r.into_rows())
        .map(|r| r.len())
        .unwrap_or(0);

    let catalog_bytes = file_size_or_zero(&path.join("catalog.bin"));
    let pages_bytes = file_size_or_zero(&path.join("pages.db"));
    let wal_bytes = file_size_or_zero(&path.join("dappsql.wal"));
    let (idx_files, idx_bytes) = dir_files_size(&path.join("indexes"));
    let total_bytes = catalog_bytes + pages_bytes + wal_bytes + idx_bytes;

    if parsed.has("--json") {
        let escaped_dir = json_escape(&path.display().to_string());
        println!(
            "{{\"version\":\"{}\",\"data_dir\":\"{}\",\"tables\":{},\"indexes\":{},\"catalog_bytes\":{},\"pages_bytes\":{},\"wal_bytes\":{},\"index_snapshot_files\":{},\"index_snapshot_bytes\":{},\"total_bytes\":{}}}",
            VERSION,
            escaped_dir,
            tables,
            indexes,
            catalog_bytes,
            pages_bytes,
            wal_bytes,
            idx_files,
            idx_bytes,
            total_bytes
        );
    } else {
        println!("data_dir:        {}", path.display());
        println!("version:         {}", VERSION);
        println!("user_tables:     {}", tables);
        println!("indexes:         {}", indexes);
        println!("catalog.bin:     {}", human_bytes(catalog_bytes));
        println!("pages.db:        {}", human_bytes(pages_bytes));
        println!("dappsql.wal:     {}", human_bytes(wal_bytes));
        println!(
            "indexes/*.idx:   {} ({} files)",
            human_bytes(idx_bytes),
            idx_files
        );
        println!("total_disk:      {}", human_bytes(total_bytes));
    }
}

fn run_checkpoint(args: &[String]) {
    let parsed = ParsedArgs::parse(args, &["--help"], &["--data"]).unwrap_or_else(|e| {
        eprintln!("error: {}", e);
        std::process::exit(2);
    });
    if parsed.has("--help") {
        print_subcommand_help(Some("checkpoint"));
        return;
    }

    let path = require_existing_data_dir(&parsed, "checkpoint");
    let db = Database::open(&path, DatabaseConfig::default()).unwrap_or_else(|e| {
        eprintln!("error: failed to open '{}': {}", path.display(), e);
        std::process::exit(1);
    });

    let t0 = Instant::now();
    db.checkpoint().unwrap_or_else(|e| {
        eprintln!("error: checkpoint failed: {}", e);
        std::process::exit(1);
    });
    let (idx_files, _) = dir_files_size(&path.join("indexes"));
    println!(
        "Checkpoint complete for {} ({} index snapshots, {:.2} ms)",
        path.display(),
        idx_files,
        t0.elapsed().as_secs_f64() * 1000.0
    );
}

fn run_backup(args: &[String]) {
    let parsed = ParsedArgs::parse(args, &["--help", "--force"], &["--data", "--out"])
        .unwrap_or_else(|e| {
            eprintln!("error: {}", e);
            std::process::exit(2);
        });
    if parsed.has("--help") {
        print_subcommand_help(Some("backup"));
        return;
    }

    let src = require_existing_data_dir(&parsed, "backup");
    let Some(out_str) = parsed.get("--out") else {
        eprintln!("error: 'backup' requires --out <dest_dir>");
        std::process::exit(2);
    };
    let dst = PathBuf::from(out_str);

    if dst.exists() {
        let has_entries = fs::read_dir(&dst)
            .map(|mut it| it.next().is_some())
            .unwrap_or(false);
        if has_entries && !parsed.has("--force") {
            eprintln!(
                "error: destination '{}' is not empty (pass --force to overwrite)",
                dst.display()
            );
            std::process::exit(1);
        }
    }

    let t0 = Instant::now();
    // Open and checkpoint source DB so on-disk pages, catalog, WAL, and index snapshots are consistent.
    {
        let db = Database::open(&src, DatabaseConfig::default()).unwrap_or_else(|e| {
            eprintln!("error: failed to open '{}': {}", src.display(), e);
            std::process::exit(1);
        });
        db.checkpoint().unwrap_or_else(|e| {
            eprintln!("error: checkpoint before backup failed: {}", e);
            std::process::exit(1);
        });
    }

    fs::create_dir_all(&dst).unwrap_or_else(|e| {
        eprintln!("error: failed to create '{}': {}", dst.display(), e);
        std::process::exit(1);
    });

    let mut copied_bytes = 0u64;
    for name in ["catalog.bin", "pages.db", "dappsql.wal"] {
        let s = src.join(name);
        if s.exists() {
            copied_bytes += fs::copy(&s, dst.join(name)).unwrap_or_else(|e| {
                eprintln!("error: failed to copy '{}': {}", s.display(), e);
                std::process::exit(1);
            });
        }
    }

    let src_idx = src.join("indexes");
    if src_idx.exists() {
        let dst_idx = dst.join("indexes");
        fs::create_dir_all(&dst_idx).unwrap_or_else(|e| {
            eprintln!("error: failed to create '{}': {}", dst_idx.display(), e);
            std::process::exit(1);
        });
        for entry in fs::read_dir(&src_idx)
            .unwrap_or_else(|e| {
                eprintln!("error: failed to read '{}': {}", src_idx.display(), e);
                std::process::exit(1);
            })
            .flatten()
        {
            let p = entry.path();
            if p.is_file()
                && let Some(fname) = p.file_name()
            {
                copied_bytes += fs::copy(&p, dst_idx.join(fname)).unwrap_or_else(|e| {
                    eprintln!("error: failed to copy '{}': {}", p.display(), e);
                    std::process::exit(1);
                });
            }
        }
    }

    println!(
        "Backup complete: {} -> {} ({}, {:.2} ms)",
        src.display(),
        dst.display(),
        human_bytes(copied_bytes),
        t0.elapsed().as_secs_f64() * 1000.0
    );
}

fn run_info(args: &[String]) {
    let parsed = ParsedArgs::parse(args, &["--help", "--json"], &[]).unwrap_or_else(|e| {
        eprintln!("error: {}", e);
        std::process::exit(2);
    });
    if parsed.has("--help") {
        print_subcommand_help(Some("info"));
        return;
    }

    let cfg = DatabaseConfig::default();
    let workers = cfg.effective_workers();
    let crc_hw = crc32c_hw_available();

    if parsed.has("--json") {
        println!(
            "{{\"version\":\"{}\",\"os\":\"{}\",\"arch\":\"{}\",\"cpu_cores\":{},\"crc32c_hw\":{},\"default_page_size\":{},\"default_buffer_pool_bytes\":{},\"default_buffer_pool_shards\":{},\"default_work_mem_bytes\":{},\"default_vector_batch_size\":{}}}",
            VERSION,
            env::consts::OS,
            env::consts::ARCH,
            workers,
            crc_hw,
            cfg.page_size,
            cfg.buffer_pool_size,
            cfg.buffer_pool_shards,
            cfg.work_mem,
            cfg.vector_batch_size
        );
    } else {
        println!("version:            {}", VERSION);
        println!(
            "platform:           {}/{}",
            env::consts::OS,
            env::consts::ARCH
        );
        println!("cpu_cores:          {}", workers);
        println!("crc32c:             {}", crc32c_backend_name());
        println!("default_page_size:  {} B", cfg.page_size);
        println!(
            "default_buf_pool:   {} ({} shards)",
            human_bytes(cfg.buffer_pool_size as u64),
            cfg.buffer_pool_shards
        );
        println!("default_work_mem:   {}", human_bytes(cfg.work_mem as u64));
        println!("vector_batch_size:  {} rows", cfg.vector_batch_size);
    }
}

fn run_benchmarks() {
    println!("==================================================================");
    println!(
        "  DappsQL {} Performance Benchmark Suite (Rust Vectorized)",
        VERSION
    );
    println!("==================================================================");

    // 1. Hardware CRC32C Throughput
    let page_buf = vec![0xA5u8; 8192];
    let iters = 100_000u64;
    let t0 = Instant::now();
    let mut acc = 0u32;
    for _ in 0..iters {
        acc ^= crc32c(&page_buf);
    }
    let dt = t0.elapsed().as_secs_f64();
    let gb_s = (iters as f64 * 8192.0) / (1024.0 * 1024.0 * 1024.0) / dt;
    println!(
        "[1] CRC32C (8KiB pages x {}): {:.2} ms  => {:.2} GB/s (check=0x{:08x})",
        iters,
        dt * 1000.0,
        gb_s,
        acc
    );

    // 2. Bulk Insert into indexed tables (in-memory MVCC + SlottedPage + B+Tree)
    let db = Database::open_in_memory().unwrap();
    db.execute(
        "CREATE TABLE users (id INT PRIMARY KEY, region INT NOT NULL, name TEXT NOT NULL, balance DOUBLE NOT NULL);
         CREATE TABLE orders (id INT PRIMARY KEY, user_id INT NOT NULL, amount DOUBLE NOT NULL);
         CREATE INDEX idx_orders_user ON orders (user_id);",
    )
    .unwrap();

    let n_users = 20_000;
    let t0 = Instant::now();
    let mut sess = db.new_session();
    sess.execute("BEGIN;").unwrap();
    for chunk_start in (0..n_users).step_by(500) {
        let mut sql = String::from("INSERT INTO users VALUES ");
        for i in chunk_start..(chunk_start + 500).min(n_users) {
            if i > chunk_start {
                sql.push(',');
            }
            sql.push_str(&format!(
                "({}, {}, 'user_{}', {:.2})",
                i + 1,
                i % 10,
                i + 1,
                (i % 1000) as f64 * 1.5
            ));
        }
        sql.push(';');
        sess.execute(&sql).unwrap();
    }
    sess.execute("COMMIT;").unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[2] Bulk INSERT {} indexed rows (MVCC + SlottedPage + PK B+Tree): {:.2} ms  => {:.0} rows/sec",
        n_users,
        dt * 1000.0,
        n_users as f64 / dt
    );

    let n_orders = 50_000;
    let t0 = Instant::now();
    sess.execute("BEGIN;").unwrap();
    for chunk_start in (0..n_orders).step_by(500) {
        let mut sql = String::from("INSERT INTO orders VALUES ");
        for i in chunk_start..(chunk_start + 500).min(n_orders) {
            if i > chunk_start {
                sql.push(',');
            }
            sql.push_str(&format!(
                "({}, {}, {:.2})",
                i + 1,
                (i % n_users) + 1,
                ((i * 17) % 500) as f64 + 0.99
            ));
        }
        sql.push(';');
        sess.execute(&sql).unwrap();
    }
    sess.execute("COMMIT;").unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[3] Bulk INSERT {} orders (PK + Secondary B+Tree): {:.2} ms  => {:.0} rows/sec",
        n_orders,
        dt * 1000.0,
        n_orders as f64 / dt
    );

    // 3. OLTP Point Lookup via B+Tree IndexScan
    let lookups = 5_000;
    let t0 = Instant::now();
    for i in 1..=lookups {
        let id = (i * 7) % n_users + 1;
        let res = sess
            .execute_one(&format!(
                "SELECT id, name, balance FROM users WHERE id = {};",
                id
            ))
            .unwrap();
        assert_eq!(res.into_rows().unwrap().len(), 1);
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[4] OLTP B+Tree Index Point Lookups ({} queries): {:.2} ms  => {:.0} QPS ({:.1} us/query)",
        lookups,
        dt * 1000.0,
        lookups as f64 / dt,
        (dt * 1_000_000.0) / lookups as f64
    );

    // 4. OLAP Vectorized Scan + Filter + Global Aggregate over 50,000 orders
    let t0 = Instant::now();
    let res = sess
        .execute_one("SELECT COUNT(*), SUM(amount), AVG(amount) FROM orders WHERE amount > 200.0;")
        .unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[5] OLAP Vectorized Scan + Filter + Aggregate (50k rows): {:.2} ms  => {:.2} M rows/sec",
        dt * 1000.0,
        (n_orders as f64 / dt) / 1_000_000.0
    );
    print!("    Result: {}", res.format_table().replace('\n', " | "));
    println!();

    // 5. FxHash Join + Group By + Top-N (20k users JOIN 50k orders)
    let t0 = Instant::now();
    let res = sess
        .execute_one(
            "SELECT u.region, COUNT(*) AS cnt, SUM(o.amount) AS revenue \
             FROM users u JOIN orders o ON u.id = o.user_id \
             WHERE o.amount > 100.0 \
             GROUP BY u.region \
             ORDER BY revenue DESC \
             LIMIT 5;",
        )
        .unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[6] FxHashJoin (20k x 50k) + Filter + GroupBy + TopN(5): {:.2} ms",
        dt * 1000.0
    );
    println!("{}", res.format_table());

    // 6. B+Tree 20,000 random deletions benchmark
    let t0 = Instant::now();
    let mut tree = dappsql::index::BPlusTree::<i64, u64>::new(64).unwrap();
    let pairs: Vec<(i64, u64)> = (0..50_000).map(|i| (i, i as u64)).collect();
    tree.bulk_load(&pairs);
    for i in 0..20_000 {
        let k = (i * 7919) % 50_000;
        tree.delete(&k, None);
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[7] B+Tree bulk_load(50k) + 20k O(log N) deletes: {:.2} ms (remaining={})",
        dt * 1000.0,
        tree.len()
    );
    println!("==================================================================");
}

fn run_prod_benchmark(args: &[String]) {
    let parsed = ParsedArgs::parse(
        args,
        &["--help", "--json"],
        &["--users", "--orders", "--data"],
    )
    .unwrap_or_else(|e| {
        eprintln!("error: {}", e);
        std::process::exit(2);
    });
    if parsed.has("--help") {
        print_subcommand_help(Some("bench-prod"));
        return;
    }

    let n_users: usize = parsed
        .get("--users")
        .and_then(|s| s.parse().ok())
        .unwrap_or(100_000);
    let n_orders: usize = parsed
        .get("--orders")
        .and_then(|s| s.parse().ok())
        .unwrap_or(300_000);
    let json_mode = parsed.has("--json");
    let data_dir = parsed.get("--data").map(str::to_string);

    let cfg = DatabaseConfig::default();
    let db = match &data_dir {
        Some(dir) => Database::open(dir, cfg.clone()).expect("open persistent db"),
        None => Database::open_in_memory_with_config(cfg.clone()).expect("open in-memory db"),
    };

    let mut sess = db.new_session();
    sess.execute(
        "CREATE TABLE users (id INT PRIMARY KEY, region INT NOT NULL, name VARCHAR(64) NOT NULL, email VARCHAR(96) NOT NULL, balance DOUBLE PRECISION NOT NULL);
         CREATE TABLE orders (id INT PRIMARY KEY, user_id INT NOT NULL, category INT NOT NULL, amount DOUBLE PRECISION NOT NULL, status VARCHAR(32) NOT NULL);
         CREATE INDEX idx_orders_user ON orders (user_id);",
    )
    .unwrap();

    // 1. Bulk Load (100k users + 300k orders = 400k rows inside transaction, 1k batches)
    let batch = 1_000usize;
    let t_bulk = Instant::now();
    sess.execute("BEGIN;").unwrap();
    for s in (0..n_users).step_by(batch) {
        let end = (s + batch).min(n_users);
        let mut sql = String::with_capacity(batch * 64);
        sql.push_str("INSERT INTO users VALUES ");
        for i in s..end {
            if i > s {
                sql.push(',');
            }
            let uid = i + 1;
            let region = i % 20;
            let bal = (i % 1000) as f64 * 1.5 + 10.0;
            use std::fmt::Write;
            let _ = write!(
                sql,
                "({},{},'user_{}','user_{}@bench.io',{:.2})",
                uid, region, uid, uid, bal
            );
        }
        sql.push(';');
        sess.execute(&sql).unwrap();
    }
    sess.execute("COMMIT;").unwrap();

    let statuses = ["paid", "shipped", "pending", "delivered"];
    sess.execute("BEGIN;").unwrap();
    for s in (0..n_orders).step_by(batch) {
        let end = (s + batch).min(n_orders);
        let mut sql = String::with_capacity(batch * 48);
        sql.push_str("INSERT INTO orders VALUES ");
        for i in s..end {
            if i > s {
                sql.push(',');
            }
            let oid = i + 1;
            let uid = (i % n_users) + 1;
            let cat = i % 15;
            let amt = ((i * 17) % 500) as f64 + 0.99;
            let st = statuses[i & 3];
            use std::fmt::Write;
            let _ = write!(sql, "({},{},{},{:.2},'{}')", oid, uid, cat, amt, st);
        }
        sql.push(';');
        sess.execute(&sql).unwrap();
    }
    sess.execute("COMMIT;").unwrap();
    let bulk_sec = t_bulk.elapsed().as_secs_f64();
    let bulk_rows_sec = (n_users + n_orders) as f64 / bulk_sec;

    sess.execute("ANALYZE users; ANALYZE orders;").unwrap();

    let q_scan = "SELECT COUNT(*), SUM(amount), AVG(amount), MIN(amount), MAX(amount) FROM orders WHERE amount > 200.0;";
    let q_join = "SELECT u.region, COUNT(*) AS cnt, SUM(o.amount) AS revenue FROM users u JOIN orders o ON u.id = o.user_id WHERE o.amount > 100.0 GROUP BY u.region ORDER BY revenue DESC LIMIT 10;";
    let q_win = "SELECT region, id, balance, ROW_NUMBER() OVER (PARTITION BY region ORDER BY balance DESC, id ASC) AS rn FROM users WHERE region < 3 ORDER BY region ASC, rn ASC LIMIT 20;";

    // Warmup
    let _ = sess.execute_one(q_scan).unwrap();
    let _ = sess.execute_one(q_join).unwrap();
    for i in 1..=50 {
        let _ = sess
            .execute_one(&format!(
                "SELECT id, name, balance FROM users WHERE id = {};",
                i
            ))
            .unwrap();
    }

    // 2. OLTP PK Point Lookup (1 thread, 2,000 queries)
    let point_lookups = 2_000usize;
    let mut lat_us = Vec::with_capacity(point_lookups);
    let t0 = Instant::now();
    for i in 1..=point_lookups {
        let uid = (i * 7919) % n_users + 1;
        let q0 = Instant::now();
        let rows = sess
            .execute_one(&format!(
                "SELECT id, name, balance FROM users WHERE id = {};",
                uid
            ))
            .unwrap()
            .into_rows()
            .unwrap();
        lat_us.push(q0.elapsed().as_secs_f64() * 1e6);
        assert_eq!(rows.len(), 1);
    }
    let dt_pt = t0.elapsed().as_secs_f64();
    lat_us.sort_by(|a, b| a.total_cmp(b));
    let pt_qps = point_lookups as f64 / dt_pt;
    let pt_p50 = lat_us[lat_us.len() / 2];
    let pt_p99 = lat_us[(lat_us.len() * 99) / 100];

    // 3. Concurrent Multi-Client OLTP PK Lookups (4 threads x 1,000 queries)
    let conc_threads = 4usize;
    let conc_per = 1_000usize;
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(conc_threads);
        for tid in 0..conc_threads {
            let db_ref = &db;
            handles.push(scope.spawn(move || {
                let mut ws = db_ref.new_session();
                let base = tid * 10_007;
                for i in 1..=conc_per {
                    let uid = (base + i * 7919) % n_users + 1;
                    let r = ws
                        .execute_one(&format!(
                            "SELECT id, name, balance FROM users WHERE id = {};",
                            uid
                        ))
                        .unwrap()
                        .into_rows()
                        .unwrap();
                    assert_eq!(r.len(), 1);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
    let dt_conc = t0.elapsed().as_secs_f64();
    let conc_qps = (conc_threads * conc_per) as f64 / dt_conc;

    // 4. Secondary Index Lookup (500 queries)
    let range_lookups = 500usize;
    let t0 = Instant::now();
    for i in 1..=range_lookups {
        let uid = (i * 3571) % n_users + 1;
        let rows = sess
            .execute_one(&format!(
                "SELECT id, amount, status FROM orders WHERE user_id = {};",
                uid
            ))
            .unwrap()
            .into_rows()
            .unwrap();
        assert!(!rows.is_empty());
    }
    let sec_qps = range_lookups as f64 / t0.elapsed().as_secs_f64();

    // 5. OLTP Durable ACID Updates (200 committed txns with WAL fsync)
    let updates = 200usize;
    let t0 = Instant::now();
    for i in 1..=updates {
        let uid = (i * 1009) % n_users + 1;
        sess.execute("BEGIN;").unwrap();
        sess.execute(&format!(
            "UPDATE users SET balance = balance + 1.50 WHERE id = {};",
            uid
        ))
        .unwrap();
        sess.execute("COMMIT;").unwrap();
    }
    let upd_tps = updates as f64 / t0.elapsed().as_secs_f64();

    // 6. OLAP Scan + Filter + Agg (median of 5)
    let mut scan_ms = Vec::new();
    let mut scan_cnt = 0i64;
    for _ in 0..5 {
        let t0 = Instant::now();
        let rows = sess.execute_one(q_scan).unwrap().into_rows().unwrap();
        scan_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        scan_cnt = rows[0][0].as_i64().unwrap();
    }
    scan_ms.sort_by(|a, b| a.total_cmp(b));
    let scan_med = scan_ms[scan_ms.len() / 2];

    // 7. OLAP Join 100k x 300k + GroupBy + TopN (median of 5)
    let mut join_ms = Vec::new();
    let mut join_top_cnt = 0i64;
    for _ in 0..5 {
        let t0 = Instant::now();
        let rows = sess.execute_one(q_join).unwrap().into_rows().unwrap();
        join_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        join_top_cnt = rows[0][1].as_i64().unwrap();
    }
    join_ms.sort_by(|a, b| a.total_cmp(b));
    let join_med = join_ms[join_ms.len() / 2];

    // 8. OLAP Analytical Window Function (median of 5)
    let mut win_ms = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let rows = sess.execute_one(q_win).unwrap().into_rows().unwrap();
        win_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(rows.len(), 20);
    }
    win_ms.sort_by(|a, b| a.total_cmp(b));
    let win_med = win_ms[win_ms.len() / 2];

    // 9. Clean Checkpoint & Cold Restart (Persistent B+Tree `.idx` reload)
    let restart_ms = if let Some(dir) = &data_dir {
        sess.execute("CHECKPOINT;").unwrap();
        drop(sess);
        drop(db);
        let t0 = Instant::now();
        let reopened = Database::open(dir, cfg).unwrap();
        let check = reopened
            .execute_one("SELECT id, name FROM users WHERE id = 42;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(check.len(), 1);
        t0.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };

    if json_mode {
        println!(
            "{{\"engine\":\"DappsQL 0.3 (Embed)\",\"bulk_load_ms\":{:.2},\"bulk_load_rows_sec\":{:.1},\"oltp_pk_1t_qps\":{:.1},\"oltp_pk_1t_p50_us\":{:.1},\"oltp_pk_1t_p99_us\":{:.1},\"oltp_pk_4t_qps\":{:.1},\"oltp_sec_idx_qps\":{:.1},\"oltp_acid_update_tps\":{:.1},\"olap_scan_agg_ms\":{:.2},\"olap_join_groupby_ms\":{:.2},\"olap_window_ms\":{:.2},\"checkpoint_restart_ms\":{:.2},\"verify_scan_count\":{},\"verify_join_top_cnt\":{}}}",
            bulk_sec * 1000.0,
            bulk_rows_sec,
            pt_qps,
            pt_p50,
            pt_p99,
            conc_qps,
            sec_qps,
            upd_tps,
            scan_med,
            join_med,
            win_med,
            restart_ms,
            scan_cnt,
            join_top_cnt
        );
    } else {
        println!(
            "DappsQL 0.3 (Embed): bulk={:.0} rows/s | PK 1T={:.0} QPS (p50={:.1}us) | PK 4T={:.0} QPS | SecIdx={:.0} QPS | Upd={:.0} TPS | Scan={:.2}ms | Join={:.2}ms | Win={:.2}ms | Restart={:.2}ms",
            bulk_rows_sec,
            pt_qps,
            pt_p50,
            conc_qps,
            sec_qps,
            upd_tps,
            scan_med,
            join_med,
            win_med,
            restart_ms
        );
    }
}
