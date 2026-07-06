use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use ocel_annotate::annotate::Cache;
use ocel_annotate::{annotate, ChatClient, LlmConfig, Task};

/// LLM-assisted annotation for OCEL 2.0 logs.
///
/// Classifies target events and writes the label (plus provenance) as event
/// attributes — nothing is added, dropped, or rewritten. Endpoint via env:
/// `OCEL_LLM_MODEL` (required), `OCEL_LLM_BASE_URL` (default: local Ollama),
/// `OCEL_LLM_API_KEY` (optional).
#[derive(Debug, Parser)]
#[command(name = "ocel-annotate", version, about)]
struct Cli {
    /// Input OCEL file.
    #[arg(long = "in", value_name = "FILE")]
    input: PathBuf,
    /// Task JSON file.
    #[arg(long)]
    task: PathBuf,
    /// Output OCEL file.
    #[arg(long)]
    out: PathBuf,
    /// Texts per LLM request.
    #[arg(long, default_value_t = 16)]
    batch_size: usize,
    /// Label cache (default: `<task name>.cache.json` next to the task file).
    #[arg(long)]
    cache: Option<PathBuf>,
}

fn emit(value: &serde_json::Value) {
    println!("{value}");
}

fn load_cache(path: &Path) -> Cache {
    match std::fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str(&raw).unwrap_or_else(|err| {
            eprintln!("ignoring unreadable cache {}: {err}", path.display());
            Cache::default()
        }),
        Err(_) => Cache::default(),
    }
}

fn run(cli: &Cli) -> Result<(), Box<dyn Error>> {
    let raw = std::fs::read_to_string(&cli.task)
        .map_err(|e| format!("cannot read task {}: {e}", cli.task.display()))?;
    let task: Task = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid task {}: {e}", cli.task.display()))?;

    let config = LlmConfig::from_env()?;
    eprintln!(
        "task '{}' → {} (model {}) — event text is sent to this endpoint",
        task.name, config.base_url, config.model
    );
    let client = ChatClient::from_config(&config);

    let cache_path = cli.cache.clone().unwrap_or_else(|| {
        cli.task
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!("{}.cache.json", task.name))
    });
    let mut cache = load_cache(&cache_path);

    let log = ocel::io::read_path(&cli.input)?;
    let (annotated, report) = annotate(
        &task,
        &client,
        &mut cache,
        log,
        cli.batch_size,
        |done, total| {
            emit(&serde_json::json!({
                "event": "progress", "stage": task.name, "done": done, "total": total,
            }));
        },
    )?;

    std::fs::write(&cache_path, serde_json::to_string(&cache)?)
        .map_err(|e| format!("cannot write cache {}: {e}", cache_path.display()))?;

    let counts: Vec<String> = report
        .label_counts
        .iter()
        .map(|(label, n)| format!("{label} x{n}"))
        .collect();
    let stages: Vec<String> = report
        .stage_counts
        .iter()
        .map(|(by, n)| format!("{by} x{n}"))
        .collect();
    eprintln!(
        "annotated {} of {} targeted events ({} from cache, {} left unlabeled): {} — decided by {}",
        report.labeled,
        report.targeted,
        report.cache_hits,
        report.unlabeled,
        counts.join(", "),
        stages.join(", ")
    );
    ocel::io::write_path(&annotated, &cli.out)?;
    eprintln!("wrote {}", cli.out.display());
    emit(&serde_json::json!({
        "event": "done",
        "events": annotated.events.len(),
        "objects": annotated.objects.len(),
    }));
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
