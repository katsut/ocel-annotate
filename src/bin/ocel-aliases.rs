use std::error::Error;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use ocel_annotate::aliases::{
    propose, propose_with_embeddings, to_recipe, AliasProposals, DEFAULT_MIN_COSINE,
    DEFAULT_SIMILARITY,
};
use ocel_annotate::{ChatClient, LlmConfig};

/// Identity-resolution proposals for OCEL 2.0 logs.
///
/// `propose` writes candidate "same entity" groups for review; after a human
/// sets `approved: true` on the good ones, `table` turns them into an
/// ocel-transform recipe with a `mapObjectIds` step. Nothing merges without
/// that explicit approval.
#[derive(Debug, Parser)]
#[command(name = "ocel-aliases", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Propose alias groups for one object type.
    Propose {
        /// Input OCEL file.
        #[arg(long = "in", value_name = "FILE")]
        input: PathBuf,
        /// Object type to scan (e.g. `user`).
        #[arg(long = "type")]
        object_type: String,
        /// Proposal file to write (JSON, reviewable).
        #[arg(long)]
        out: PathBuf,
        /// Jaro-Winkler threshold for name-similarity pairs.
        #[arg(long, default_value_t = DEFAULT_SIMILARITY)]
        similarity: f64,
        /// Also propose pairs by embedding similarity of the ids
        /// (needs `OCEL_LLM_MODEL`, e.g. an Ollama embedding model).
        #[arg(long)]
        embed: bool,
        /// Cosine threshold for embedding pairs.
        #[arg(long, default_value_t = DEFAULT_MIN_COSINE)]
        min_cosine: f32,
    },
    /// Turn approved proposals into an ocel-transform recipe.
    Table {
        /// Proposal file written by `propose`, reviewed by a human.
        #[arg(long = "in", value_name = "FILE")]
        input: PathBuf,
        /// Recipe file to write.
        #[arg(long)]
        out: PathBuf,
        /// Recipe name.
        #[arg(long, default_value = "apply-aliases")]
        name: String,
    },
}

fn run(cli: Cli) -> Result<(), Box<dyn Error>> {
    match cli.command {
        Command::Propose {
            input,
            object_type,
            out,
            similarity,
            embed,
            min_cosine,
        } => {
            let log = ocel::io::read_path(&input)?;
            let proposals = if embed {
                let config = LlmConfig::from_env()?;
                eprintln!(
                    "embedding ids of type '{object_type}' via {} (model {})",
                    config.base_url, config.model
                );
                let client = ChatClient::from_config(&config);
                propose_with_embeddings(&log, &object_type, similarity, &client, min_cosine)?
            } else {
                propose(&log, &object_type, similarity)
            };
            let group_count = proposals.proposals.len();
            std::fs::write(&out, serde_json::to_string_pretty(&proposals)?)?;
            eprintln!(
                "{group_count} candidate group(s) for type '{object_type}' → {}",
                out.display()
            );
            eprintln!(
                "review the file, set \"approved\": true on real matches (and fix \
                 \"canonical\" if needed), then run: ocel-aliases table --in {} --out <recipe>",
                out.display()
            );
            Ok(())
        }
        Command::Table { input, out, name } => {
            let raw = std::fs::read_to_string(&input)
                .map_err(|e| format!("cannot read proposals {}: {e}", input.display()))?;
            let proposals: AliasProposals = serde_json::from_str(&raw)
                .map_err(|e| format!("invalid proposals {}: {e}", input.display()))?;
            let approved = proposals.proposals.iter().filter(|p| p.approved).count();
            let recipe = to_recipe(&proposals, &name);
            std::fs::write(&out, serde_json::to_string_pretty(&recipe)?)?;
            eprintln!(
                "{approved} approved group(s) → {} (run it with: ocel-transform --in <log> \
                 --recipe {} --out <log>)",
                out.display(),
                out.display()
            );
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
