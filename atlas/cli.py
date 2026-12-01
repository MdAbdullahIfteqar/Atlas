"""The `atlas` command line, built with Typer.

    atlas run --config configs/hello.yaml --set seed=3 --set llm.temperature=0.5
    atlas bench --config configs/ollama.yaml --concurrency 1,8,32 --requests 64
    atlas data freeze-eval
    atlas data check-leakage --train data/processed/train.jsonl
    atlas eval closed-book --config configs/vllm.yaml --limit 50

pyproject.toml registers this module's `app` as the console script "atlas", so after
`uv sync` the command is available as `uv run atlas ...` (or `make run CONFIG=...`).
"""

# Read type hints lazily: allows `list[str] | None` everywhere.
from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from atlas.config import AtlasConfig, load_config
from atlas.tracking import log_metrics, start_run

# The app: Typer turns each decorated function into a subcommand, its type-hinted
# parameters into options, and its docstring into the --help text.
app = typer.Typer(help="Atlas experiments.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Atlas experiments."""
    # Windows consoles and redirected output often use a legacy code page (cp1252) that can't
    # encode emoji, and MLflow prints one when a run ends ("🏃 View run ..."). errors="replace"
    # writes "?" for such characters instead of crashing after the work is done.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # real text streams; test runners may swap them
            stream.reconfigure(errors="replace")
    # With only one command, Typer would make `atlas` itself that command (no "run" word).
    # Declaring a callback keeps `atlas run ...` as a subcommand, so more can be added later.


@app.command()
def run(
    # Annotated[type, typer.Option(...)] = the type check plus the option's settings.
    # exists/dir_okay: Typer checks the file is there and prints a readable error if not.
    config: Annotated[
        Path,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="Experiment YAML."),
    ],
    # --set may be repeated; each one becomes an item in the list (None when not given).
    overrides: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override a config value, e.g. --set llm.temperature=0.5."),
    ] = None,
) -> None:
    """Run one experiment: load the config, open an MLflow run, log hello=1, print the run id."""
    try:
        cfg = load_config(config, overrides or [])
    # ValueError covers bad YAML/overrides and pydantic's ValidationError (a ValueError subclass).
    except ValueError as exc:
        typer.echo(f"Error: invalid config {config}: {exc}", err=True)  # err=True -> stderr
        raise typer.Exit(code=1) from exc  # non-zero exit tells shells and CI it failed

    try:
        with start_run(cfg) as active:
            log_metrics({"hello": 1.0})  # placeholder metric until Stage 1 calls an LLM
    except KeyError as exc:  # e.g. prompt_id names a prompt that doesn't exist
        typer.echo(f"Error: {exc.args[0]}", err=True)
        raise typer.Exit(code=1) from exc

    # The 32-hex-character MLflow run id: find the run in the UI or with MlflowClient.get_run.
    typer.echo(f"run_id: {active.info.run_id}")


def _load_or_exit(config: Path, overrides: list[str] | None) -> AtlasConfig:
    """Load the config, or print a readable error and exit 1 (shared by the commands below)."""
    try:
        return load_config(config, overrides or [])
    except ValueError as exc:
        typer.echo(f"Error: invalid config {config}: {exc}", err=True)
        raise typer.Exit(code=1) from exc


# `atlas bench ...`: benchmarks. `atlas bench --config X` (no subcommand) runs the LLM
# throughput benchmark from Stage 1; `atlas bench stores` runs the vector store bake-off.
bench_app = typer.Typer(help="Benchmarks.", invoke_without_command=True)
app.add_typer(bench_app, name="bench")


@bench_app.callback()
def bench(
    ctx: typer.Context,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="Experiment YAML."),
    ] = None,
    concurrency: Annotated[
        str, typer.Option(help="Comma-separated parallel request counts, e.g. 1,8,32.")
    ] = "1,8,32",
    requests: Annotated[int, typer.Option(help="Requests sent at each level.")] = 64,
    out_dir: Annotated[Path, typer.Option(help="Where bench_<backend>.csv is written.")] = Path(
        "results"
    ),
    overrides: Annotated[list[str] | None, typer.Option("--set", help="Override a value.")] = None,
    adapters: Annotated[
        str | None, typer.Option(help="Served LoRAs to compare, e.g. atlas-lora,atlas-qlora,base.")
    ] = None,
) -> None:
    """LLM throughput: tokens/s, latency and time to first token at each concurrency level."""
    if ctx.invoked_subcommand is not None:  # e.g. `atlas bench stores`: let it run instead
        return
    if config is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(code=2)
    # Imported here, not at the top: `atlas --help` and `atlas run` don't need the benchmark.
    from atlas.bench.throughput import run_benchmark

    cfg = _load_or_exit(config, overrides)
    try:
        levels = [int(x) for x in concurrency.split(",") if x.strip()]  # "1,8,32" -> [1, 8, 32]
    except ValueError as exc:
        typer.echo(f"Error: --concurrency must look like 1,8,32, got {concurrency!r}", err=True)
        raise typer.Exit(code=2) from exc

    adapter_list = [a.strip() for a in adapters.split(",") if a.strip()] if adapters else None
    results = run_benchmark(cfg, levels, requests, out_dir=out_dir, adapters=adapter_list)
    # One line per level, aligned like a small table.
    for r in results:
        ttft = f"{r.ttft_p50_s:.3f}s" if r.ttft_p50_s is not None else "n/a"
        typer.echo(
            f"{r.adapter:<12} concurrency {r.concurrency:>3}: {r.output_tokens_per_s:8.1f} tok/s  "
            f"{r.requests_per_s:6.2f} req/s  p50 {r.latency_p50_s:.3f}s  "
            f"p95 {r.latency_p95_s:.3f}s  ttft p50 {ttft}"
        )
    typer.echo(f"csv: {out_dir / f'bench_{cfg.llm.backend}.csv'}")


@bench_app.command("stores")
def bench_stores(
    stores: Annotated[str, typer.Option(help="Comma-separated store types.")] = (
        "faiss,chroma,pgvector,weaviate,milvus,pinecone"
    ),
    n_queries: Annotated[int, typer.Option(help="Test questions used as queries.")] = 200,
    strategy: Annotated[str, typer.Option(help="Which chunks_<strategy>.jsonl to load.")] = (
        "fixed"
    ),
    out: Annotated[Path, typer.Option(help="CSV output path.")] = Path("results/bench_stores.csv"),
) -> None:
    """Vector store bake-off: index time, query p50/p95, recall@10 vs exact, filter check."""
    from atlas.bench.stores import log_store_bench, run_store_bench
    from atlas.data.pubmedqa import load_eval
    from atlas.embed.st import Embedder
    from atlas.jsonl import read_jsonl
    from atlas.retrieve.indexes import ensure_chunks

    chunks = read_jsonl(ensure_chunks(strategy))
    embedder = Embedder()  # cached: re-running the bake-off doesn't re-embed anything
    vecs = embedder.encode([c["text"] for c in chunks])
    queries = embedder.encode([q["question"] for q in load_eval()[:n_queries]])
    names = [s.strip() for s in stores.split(",") if s.strip()]
    rows = run_store_bench(names, chunks, vecs, queries, out_path=out)
    log_store_bench(rows, out)
    for r in rows:
        if r["status"] == "ok":
            typer.echo(
                f"{r['store']:<9} index {r['index_time_s']:7.2f}s  p50 {r['query_p50_ms']:6.1f}ms"
                f"  p95 {r['query_p95_ms']:6.1f}ms  recall@10 {r['recall_at_10']:.3f}"
                f"  filter {'ok' if r['filter_ok'] else 'FAIL'}"
            )
        else:
            typer.echo(f"{r['store']:<9} {r['status']}")
    typer.echo(f"csv: {out}")


# `atlas data ...`: a group of dataset commands. add_typer mounts a sub-app under a name.
data_app = typer.Typer(help="Dataset commands.", no_args_is_help=True)
app.add_typer(data_app, name="data")


@data_app.command("freeze-eval")
def data_freeze_eval() -> None:
    """Download PubMedQA pqa_labeled and freeze it as data/eval/pubmedqa_test.jsonl (once)."""
    from atlas.data.pubmedqa import freeze_eval

    try:
        path = freeze_eval()
    except FileExistsError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    manifest = (path.parent / "MANIFEST.json").read_text(encoding="utf-8")
    typer.echo(f"wrote {path}\n{manifest}")


@data_app.command("check-leakage")
def data_check_leakage(
    train: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Training rows (JSONL).")
    ],
) -> None:
    """Fail (exit 1) if any training question also appears in the frozen test split."""
    from atlas.data.pubmedqa import check_no_overlap, load_eval, read_jsonl

    overlap = check_no_overlap(read_jsonl(train), load_eval())
    if overlap:
        shown = ", ".join(overlap[:20])  # don't flood the terminal
        typer.echo(f"LEAKAGE: {len(overlap)} training rows are in the test set: {shown}", err=True)
        raise typer.Exit(code=1)
    typer.echo("no overlap with the test split")


# `atlas eval ...`: evaluation commands.
eval_app = typer.Typer(help="Evaluation commands.", no_args_is_help=True)
app.add_typer(eval_app, name="eval")


@eval_app.command("closed-book")
def eval_closed_book(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="Experiment YAML."),
    ],
    limit: Annotated[int | None, typer.Option(help="Only the first N questions.")] = None,
    workers: Annotated[int, typer.Option(help="Questions sent in parallel.")] = 1,
    prompt: Annotated[
        str, typer.Option(help="Prompt id; replaces the config's prompt_id.")
    ] = "v002_closed_book",
    overrides: Annotated[list[str] | None, typer.Option("--set", help="Override a value.")] = None,
) -> None:
    """V0: answer the frozen PubMedQA test questions with no retrieval, score, log to MLflow."""
    import mlflow

    from atlas.eval.closed_book import run_closed_book

    cfg = _load_or_exit(config, overrides)
    # Backend configs default to the plain v001 prompt; V0 needs the "Answer: X" prompt. The
    # replaced prompt_id is what gets logged, so the run records the prompt actually used.
    cfg = cfg.model_copy(update={"prompt_id": prompt})
    metrics = run_closed_book(cfg, limit=limit, workers=workers)
    for name, value in metrics.items():
        typer.echo(f"{name}: {value:.4f}")
    typer.echo(f"run_id: {mlflow.last_active_run().info.run_id}")  # the run that just ended


# `atlas ingest ...`: corpus and chunking commands.
ingest_app = typer.Typer(help="Corpus and chunking commands.", no_args_is_help=True)
app.add_typer(ingest_app, name="ingest")


@ingest_app.command("build-corpus")
def ingest_build_corpus(
    max_artificial: Annotated[
        int, typer.Option(help="pqa_artificial abstracts added as distractors (0 = none).")
    ] = 20000,
) -> None:
    """Build data/processed/corpus.jsonl from PubMedQA abstracts (deduplicated)."""
    from atlas.ingest.corpus import build_corpus, load_corpus

    path = build_corpus(max_artificial=max_artificial)
    typer.echo(f"wrote {len(load_corpus())} documents to {path}")


@ingest_app.command("chunk")
def ingest_chunk(
    strategy: Annotated[str, typer.Option(help="Chunker name: fixed, recursive or semantic.")] = (
        "fixed"
    ),
    chunk_size: Annotated[int, typer.Option(help="Max tokens per chunk.")] = 256,
    overlap: Annotated[int, typer.Option(help="Tokens shared by neighbouring chunks.")] = 32,
) -> None:
    """Split data/processed/corpus.jsonl into data/processed/chunks_<strategy>.jsonl."""
    from atlas.ingest.chunking import chunk_corpus, get_chunker
    from atlas.ingest.corpus import PROCESSED_DIR, load_corpus
    from atlas.jsonl import write_jsonl

    # The semantic chunker sizes chunks differently (max_chunk_size), so only pass sizes to the
    # window-based strategies.
    kwargs = {} if strategy == "semantic" else {"chunk_size": chunk_size, "overlap": overlap}
    chunks = chunk_corpus(load_corpus(), get_chunker(strategy, **kwargs))
    path = PROCESSED_DIR / f"chunks_{strategy}.jsonl"
    write_jsonl((c.to_dict() for c in chunks), path)
    typer.echo(f"wrote {len(chunks)} chunks to {path}")


@app.command("embed")
def embed_chunks(
    chunks: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="data/processed/chunks_<s>.jsonl")
    ],
    model: Annotated[str, typer.Option(help="sentence-transformers model id.")] = (
        "sentence-transformers/all-MiniLM-L6-v2"
    ),
) -> None:
    """Embed every chunk -> embeddings_<strategy>_<model>.npy plus a matching .ids.txt."""
    import numpy as np

    from atlas.embed.st import Embedder
    from atlas.jsonl import read_jsonl

    rows = read_jsonl(chunks)
    vecs = Embedder(model_name=model).encode([r["text"] for r in rows])
    # "chunks_fixed.jsonl" -> "fixed"; "org/all-MiniLM-L6-v2" -> "all-MiniLM-L6-v2"
    strategy = chunks.stem.removeprefix("chunks_")
    base = chunks.parent / f"embeddings_{strategy}_{model.split('/')[-1]}"
    np.save(base.with_suffix(".npy"), vecs)
    # Row i of the .npy is the chunk on line i of the .ids.txt.
    base.with_suffix(".ids.txt").write_text("\n".join(r["chunk_id"] for r in rows) + "\n")
    typer.echo(f"saved {vecs.shape} to {base.with_suffix('.npy')}")


# `atlas index ...`: build vector indexes from chunk files.
index_app = typer.Typer(help="Vector index commands.", no_args_is_help=True)
app.add_typer(index_app, name="index")


@index_app.command("build")
def index_build(
    store: Annotated[str, typer.Option(help="Vector store type.")] = "faiss",
    strategy: Annotated[str, typer.Option(help="Which chunks_<strategy>.jsonl to index.")] = (
        "fixed"
    ),
    index_type: Annotated[str, typer.Option(help="FAISS index: flat, hnsw or ivf.")] = "flat",
    model: Annotated[str, typer.Option(help="Embedding model.")] = (
        "sentence-transformers/all-MiniLM-L6-v2"
    ),
) -> None:
    """Embed chunks_<strategy>.jsonl (chunking the corpus first if needed) and save an index."""
    from atlas.retrieve.indexes import build_faiss_index

    if store != "faiss":
        typer.echo("Error: only --store faiss is saved to disk; other stores load via config")
        raise typer.Exit(code=2)
    out = build_faiss_index(strategy, model=model, index_type=index_type)
    typer.echo(f"index saved to {out}")


@app.command("search")
def search(
    query: Annotated[str, typer.Argument(help="The question to search for.")],
    k: Annotated[int, typer.Option(help="Number of results.")] = 5,
    strategy: Annotated[str, typer.Option(help="Which chunk index to search.")] = "fixed",
    retriever: Annotated[str, typer.Option(help="dense (FAISS) or bm25 (keywords).")] = "dense",
) -> None:
    """Print the k best chunks for a query: rank, score, chunk id and the start of the text."""
    from atlas.retrieve.indexes import load_bm25_retriever, load_semantic_retriever

    if retriever == "bm25":
        engine = load_bm25_retriever(strategy)  # built from the chunk file on first use
    elif retriever == "dense":
        engine = load_semantic_retriever(strategy, build_if_missing=False)
    else:
        typer.echo("Error: --retriever must be dense or bm25", err=True)
        raise typer.Exit(code=2)
    for rank, hit in enumerate(engine.retrieve(query, k), start=1):
        typer.echo(f"{rank}. {hit.score:.3f}  {hit.chunk_id}  {hit.text[:80]!r}")


@eval_app.command("retrieval")
def eval_retrieval(
    strategies: Annotated[str, typer.Option(help="Comma-separated chunkers to compare.")] = (
        "fixed,recursive,semantic"
    ),
    n: Annotated[int, typer.Option(help="Number of test questions.")] = 100,
) -> None:
    """Stage 2: recall@k and MRR per chunking strategy -> eval/reports/stage2_chunking.md."""
    from atlas.eval.retrieval import compare_chunkers

    results = compare_chunkers([s.strip() for s in strategies.split(",") if s.strip()], n=n)
    for name, m in results.items():
        typer.echo(f"{name:<10} " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))


@app.command("ask")
def ask(
    question: Annotated[str, typer.Argument(help="The question to answer.")],
    config: Annotated[
        Path,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="Experiment YAML."),
    ] = Path("configs/rag.yaml"),
    overrides: Annotated[list[str] | None, typer.Option("--set", help="Override a value.")] = None,
) -> None:
    """Answer one question with RAG: print the answer, the decision and the cited chunks."""
    from atlas.rag.pipeline import build_rag

    answer = build_rag(_load_or_exit(config, overrides))(question)
    typer.echo(answer.answer_text.strip())
    typer.echo(f"\ndecision: {answer.decision}")
    typer.echo(f"cited: {', '.join(answer.cited_ids) or '(none)'}")
    typer.echo("retrieved: " + ", ".join(c["chunk_id"] for c in answer.contexts))


@eval_app.command("rag")
def eval_rag(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="Experiment YAML."),
    ] = Path("configs/rag.yaml"),
    limit: Annotated[int | None, typer.Option(help="Only the first N questions.")] = None,
    workers: Annotated[int, typer.Option(help="Questions answered in parallel.")] = 1,
    variant: Annotated[str, typer.Option(help="Variant name for tags and report files.")] = "V1",
    overrides: Annotated[list[str] | None, typer.Option("--set", help="Override a value.")] = None,
) -> None:
    """V1: RAG on the frozen test split -> accuracy, macro-F1 and RAGAS metrics in MLflow."""
    from atlas.eval.rag_eval import run_rag_eval

    cfg = _load_or_exit(config, overrides)
    metrics = run_rag_eval(cfg, limit=limit, variant=variant, workers=workers)
    for name, value in metrics.items():
        typer.echo(f"{name}: {value:.4f}")


@eval_app.command("retrieval-recipes")
def eval_retrieval_recipes(
    configs: Annotated[str, typer.Option(help="Comma-separated recipe config paths.")] = (
        "configs/retrieval/dense.yaml,configs/retrieval/hybrid.yaml,"
        "configs/retrieval/hybrid_rerank.yaml"
    ),
    limit: Annotated[int, typer.Option(help="Test questions per recipe.")] = 300,
    skip_rag: Annotated[bool, typer.Option(help="Retrieval metrics only (no LLM calls).")] = False,
) -> None:
    """Stage 4: recall@5/MRR and V1 per recipe -> eval/reports/stage4.md + stage4_summary.json."""
    from atlas.eval.recipes import compare_recipes, default_rag_eval

    paths = [p.strip() for p in configs.split(",") if p.strip()]
    rag_eval = None if skip_rag else default_rag_eval
    summary = compare_recipes(paths, limit=limit, rag_eval=rag_eval)
    for name, m in summary["recipes"].items():
        typer.echo(f"{name:<14} " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))
    typer.echo(f"best (recall@5): {summary['best']}")


@eval_app.command("dashboard")
def eval_dashboard(
    port: Annotated[int, typer.Option(help="Port for the dashboard.")] = 8501,
) -> None:
    """Open the TruLens dashboard with every recorded evaluation (http://localhost:8501)."""
    from atlas.eval.suites.trulens_suite import run_dashboard

    run_dashboard(port=port)


# `atlas ls ...`: LangSmith datasets and experiments.
ls_app = typer.Typer(help="LangSmith commands (need LANGSMITH_API_KEY).", no_args_is_help=True)
app.add_typer(ls_app, name="ls")


@ls_app.command("sync-dataset")
def ls_sync_dataset(
    name: Annotated[str, typer.Option(help="Dataset name.")] = "atlas-pubmedqa-test",
    limit: Annotated[int | None, typer.Option(help="Only the first N questions.")] = None,
) -> None:
    """Upload the frozen test split as a LangSmith dataset (existing qids are skipped)."""
    from atlas.observability.langsmith import sync_dataset

    typer.echo(f"created {sync_dataset(name, limit=limit)} examples in {name}")


@ls_app.command("experiment")
def ls_experiment(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="Experiment YAML."),
    ],
    dataset: Annotated[str, typer.Option(help="Dataset name.")] = "atlas-pubmedqa-test",
    variant: Annotated[str, typer.Option(help="Experiment name prefix.")] = "dev",
    overrides: Annotated[list[str] | None, typer.Option("--set", help="Override a value.")] = None,
) -> None:
    """Run a config against the LangSmith dataset with exact-decision and unparsed evaluators."""
    from atlas.observability.langsmith import run_experiment

    results = run_experiment(_load_or_exit(config, overrides), dataset, variant)
    typer.echo(f"experiment: {getattr(results, 'experiment_name', results)}")


@eval_app.command("compare")
def eval_compare(
    variants: Annotated[str, typer.Option(help="Comma-separated variant tags.")] = "V0,V1",
) -> None:
    """Compare the latest MLflow run of each variant -> eval/reports/comparison.md."""
    from atlas.eval.report import compare_variants

    path = compare_variants([v.strip() for v in variants.split(",") if v.strip()])
    typer.echo(path.read_text(encoding="utf-8"))


@eval_app.command("variant")
def eval_variant(
    variant: Annotated[str, typer.Option(help="configs/variants/<variant>.yaml, e.g. v1.")],
    limit: Annotated[int | None, typer.Option(help="Only the first N questions.")] = None,
    suites: Annotated[str | None, typer.Option(help="Comma-separated, e.g. accuracy,ragas.")] = (
        None
    ),
    seeds: Annotated[str | None, typer.Option(help="Comma-separated seeds, e.g. 0,1,2.")] = None,
    workers: Annotated[int, typer.Option(help="Questions answered in parallel.")] = 1,
    check_against: Annotated[
        str | None, typer.Option(help="MLflow run id to reproduce (compares shared metrics).")
    ] = None,
    tolerance: Annotated[float, typer.Option(help="Allowed |difference| per metric.")] = 0.02,
    overrides: Annotated[list[str] | None, typer.Option("--set", help="Override a value.")] = None,
) -> None:
    """Evaluate a registered variant (its suites and seeds); optionally check reproducibility."""
    from atlas.eval.report import run_variant
    from atlas.eval.variants import adapter_params, build_suites, load_variant
    from atlas.eval.variants import check_against as check

    cfg = load_variant(variant, overrides)
    names = [s.strip() for s in suites.split(",")] if suites else None
    seed_list = [int(s) for s in seeds.split(",")] if seeds else cfg.eval.get("seeds", [0])
    if limit is None:
        limit = cfg.eval.get("limit")
    try:
        params = adapter_params(cfg)  # {} without an adapter; raises if it fails the leak guard
    except RuntimeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    out = run_variant(
        cfg,
        build_suites(cfg, names),
        limit=limit,
        seeds=seed_list,
        variant=cfg.variant or variant.upper(),
        workers=workers,
        extra_params=params,
    )
    for name, (mean, std) in out["metrics"].items():
        typer.echo(f"{name}: {mean:.4f} ± {std:.4f}")
    typer.echo(f"run_id: {out['run_id']}")
    if check_against:
        problems = check(out["metrics"], check_against, tolerance)
        if problems:
            typer.echo("NOT REPRODUCED:\n  " + "\n  ".join(problems), err=True)
            raise typer.Exit(code=1)
        typer.echo(f"reproduced {check_against} within {tolerance}")


# `atlas finetune ...`: fine-tuning data and training (Stages 6-7).
finetune_app = typer.Typer(help="Fine-tuning commands.", no_args_is_help=True)
app.add_typer(finetune_app, name="finetune")


@finetune_app.command("build-data")
def finetune_build_data(
    n_train: Annotated[int, typer.Option(help="Examples to sample from pqa_artificial.")] = 20000,
    val_frac: Annotated[float, typer.Option(help="Share held out for validation.")] = 0.05,
    include_context_frac: Annotated[
        float, typer.Option(help="Share of examples that include the abstract.")
    ] = 0.5,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 42,
) -> None:
    """Build data/processed/sft_train.jsonl + sft_val.jsonl, dropping any test-split overlap."""
    import json

    from atlas.finetune.data import build_sft_dataset

    manifest = build_sft_dataset(n_train, val_frac, include_context_frac, seed)
    typer.echo(json.dumps(manifest, indent=2))


@finetune_app.command("lora")
def finetune_lora(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="Fine-tuning YAML."),
    ] = Path("configs/finetune/lora_base.yaml"),
    overrides: Annotated[list[str] | None, typer.Option("--set", help="Override a value.")] = None,
) -> None:
    """Train a LoRA adapter (bf16 on GPU) and save it with atlas_meta.json."""
    import json

    from atlas.finetune.config import load_finetune_config
    from atlas.finetune.lora import train_lora

    meta = train_lora(load_finetune_config(config, overrides))
    typer.echo(
        json.dumps(
            {k: meta[k] for k in ("trainable_pct", "final_train_loss", "eval_loss", "train_hours")},
            indent=2,
        )
    )


@finetune_app.command("sweep")
def finetune_sweep(
    spec: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="W&B sweep YAML.")] = (
        Path("configs/finetune/sweep_lora.yaml")
    ),
    base: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Base LoRA YAML.")] = (
        Path("configs/finetune/lora_base.yaml")
    ),
    count: Annotated[int, typer.Option(help="Trials to run in this agent.")] = 12,
    sweep_id: Annotated[str | None, typer.Option(help="Join an existing sweep.")] = None,
    dry_run: Annotated[bool, typer.Option(help="Print the override sets only.")] = False,
) -> None:
    """Sweep LoRA rank, modules and learning rate with W&B (needs WANDB_API_KEY)."""
    from atlas.finetune import sweep as sw

    if dry_run:
        combos = sw.grid(sw.load_spec(spec))
        for i, params in enumerate(combos, start=1):
            typer.echo(f"{i:>2}: " + " ".join(sw.expand_overrides(params)))
        typer.echo(f"{len(combos)} override sets")
        return
    typer.echo(f"sweep: {sw.run_sweep(spec, base, count, sweep_id=sweep_id)}")


@finetune_app.command("register")
def finetune_register(
    dir: Annotated[Path, typer.Option(exists=True, file_okay=False, help="Adapter folder.")],
    name: Annotated[str, typer.Option(help="Registered model name.")] = "atlas-lora",
    alias: Annotated[str, typer.Option(help="Alias for the new version.")] = "candidate",
) -> None:
    """Register an adapter folder in the MLflow model registry (new version + alias)."""
    from atlas.finetune.registry import register_adapter

    version = register_adapter(dir, name=name, alias=alias)
    typer.echo(f"registered {name} version {version} as @{alias}: models:/{name}@{alias}")


@finetune_app.command("best")
def finetune_best(
    sweep: Annotated[
        Path, typer.Option(exists=True, file_okay=False, help="Sweep runs folder.")
    ] = (Path("outputs/sweeps")),
    metric: Annotated[str, typer.Option(help="atlas_meta.json key to minimize.")] = "eval_loss",
) -> None:
    """Print the sweep run folder with the lowest metric (register it next)."""
    from atlas.finetune.registry import pick_best

    typer.echo(str(pick_best(sweep, metric)))


# `atlas report ...`: analysis reports.
report_app = typer.Typer(help="Analysis reports.", no_args_is_help=True)
app.add_typer(report_app, name="report")


@report_app.command("lora")
def report_lora() -> None:
    """Stage 6: sweep table, chosen config, V2 vs V0 with a bootstrap CI -> stage6_lora.md."""
    from atlas.eval.lora_report import write_lora_report

    path = write_lora_report()
    typer.echo(path.read_text(encoding="utf-8"))


@finetune_app.command("qlora")
def finetune_qlora(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="Fine-tuning YAML."),
    ] = Path("configs/finetune/qlora_base.yaml"),
    overrides: Annotated[list[str] | None, typer.Option("--set", help="Override a value.")] = None,
) -> None:
    """Train the LoRA adapter on a 4-bit base model (QLoRA; needs a CUDA GPU)."""
    import json

    from atlas.finetune.config import load_finetune_config
    from atlas.finetune.qlora import train_qlora

    meta = train_qlora(load_finetune_config(config, overrides))
    keys = ("trainable_pct", "final_train_loss", "eval_loss", "peak_vram_gb", "train_hours")
    typer.echo(json.dumps({k: meta.get(k) for k in keys}, indent=2))


@bench_app.command("training")
def bench_training_cmd(
    runs: Annotated[str, typer.Option(help="Comma-separated training output folders.")],
    gpu_hourly_usd: Annotated[float, typer.Option(help="GPU price per hour (USD).")] = 2.0,
    out: Annotated[Path, typer.Option(help="CSV output path.")] = Path(
        "results/bench_training.csv"
    ),
) -> None:
    """LoRA vs QLoRA: peak VRAM, hours, cost, trainable %, adapter size, eval loss."""
    from atlas.bench.training import bench_training, markdown_table

    try:
        rows = bench_training(
            [r.strip() for r in runs.split(",") if r.strip()], gpu_hourly_usd, out
        )
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(markdown_table(rows))
    typer.echo(f"csv: {out}")


@report_app.command("qlora")
def report_qlora() -> None:
    """Stage 7: training cost, V0/V2/V3 metrics, bootstraps, conclusion -> stage7_qlora.md."""
    from atlas.eval.qlora_report import write_qlora_report

    typer.echo(write_qlora_report())


@eval_app.command("all")
def eval_all(
    variants: Annotated[str, typer.Option(help="Comma-separated variant files.")] = (
        "v0,v1,v2,v3,v4,v5"
    ),
    limit: Annotated[int | None, typer.Option(help="Only the first N questions.")] = None,
    seeds: Annotated[str, typer.Option(help="Comma-separated seeds.")] = "0,1,2",
    skip_existing: Annotated[
        bool, typer.Option(help="Skip variants already run with the same seeds/limit/commit.")
    ] = False,
) -> None:
    """Run every variant with identical seeds and limit, then print the comparison table."""
    from atlas.eval.report import compare_variants
    from atlas.eval.run_all import run_all

    names = [v.strip() for v in variants.split(",") if v.strip()]
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    tags = run_all(names, limit=limit, seeds=seed_list, skip_existing=skip_existing)
    typer.echo(compare_variants(tags).read_text(encoding="utf-8"))


@finetune_app.command("resolve")
def finetune_resolve(
    ref: Annotated[str, typer.Argument(help="models:/name@alias, models:/name/3 or a folder.")],
) -> None:
    """Print the local folder of an adapter (downloading it from the MLflow registry if needed)."""
    from atlas.finetune.registry import resolve_adapter

    typer.echo(resolve_adapter(ref))


@finetune_app.command("export")
def finetune_export(
    adapter: Annotated[str, typer.Option(help="models:/name@alias or an adapter folder.")] = (
        "models:/atlas-lora@champion"
    ),
    out: Annotated[Path, typer.Option(help="Output folder for the merged model.")] = Path(
        "outputs/merged/atlas-lora"
    ),
    gguf: Annotated[str, typer.Option(help="GGUF types, comma-separated ('' = none).")] = (
        "q4_k_m,q8_0"
    ),
    llamacpp_dir: Annotated[str | None, typer.Option(help="llama.cpp checkout.")] = None,
) -> None:
    """Merge the adapter into a bf16 base and export GGUF files for llama.cpp / Ollama."""
    import json

    from atlas.finetune.export import export

    types = [t.strip() for t in gguf.split(",") if t.strip()]
    try:
        meta = export(adapter, out, types, llamacpp_dir)
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(meta, indent=2))


# `atlas serve ...`: run exported models locally.
serve_app = typer.Typer(help="Serving commands.", no_args_is_help=True)
app.add_typer(serve_app, name="serve")


@serve_app.command("ollama-create")
def serve_ollama_create(
    gguf: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Exported GGUF file.")],
    name: Annotated[str, typer.Option(help="Ollama model name.")] = "atlas-lora",
    base: Annotated[str, typer.Option(help="Ollama base model whose template to copy.")] = (
        "llama3.2:3b"
    ),
) -> None:
    """Write a Modelfile next to the GGUF and run `ollama create <name>`."""
    from atlas.serve.ollama_model import create_model

    modelfile = create_model(gguf, name, base)
    typer.echo(f"created Ollama model {name} from {modelfile}; try: ollama run {name}")


@report_app.command("comparison")
def report_comparison(
    variants: Annotated[str, typer.Option(help="Comma-separated variant tags.")] = (
        "V0,V1,V2,V3,V4,V5"
    ),
    latency_budget: Annotated[float, typer.Option(help="Max p95 latency (s) for the pick.")] = 3.0,
) -> None:
    """Stage 8: all variants head to head -> stage8_comparison.md/.html/.png + default variant."""
    from atlas.eval.comparison import build_comparison

    out = build_comparison([v.strip() for v in variants.split(",") if v.strip()], latency_budget)
    typer.echo(out["markdown"])


# `atlas guardrails ...`: guardrail setup.
guardrails_app = typer.Typer(help="Guardrail commands.", no_args_is_help=True)
app.add_typer(guardrails_app, name="guardrails")


@guardrails_app.command("build-centroid")
def guardrails_build_centroid(
    n: Annotated[int, typer.Option(help="Training questions to average.")] = 200,
) -> None:
    """Save the topic centroid (mean embedding of n pqa_artificial questions) for TopicCheck."""
    from itertools import islice

    from atlas.data.pubmedqa import load_split
    from atlas.embed.st import Embedder
    from atlas.guardrails.input import build_centroid

    questions = [r["question"] for r in islice(load_split("pqa_artificial"), n)]
    typer.echo(f"saved {build_centroid(Embedder(), questions)} from {len(questions)} questions")


@eval_app.command("stage9")
def eval_stage9(
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Config or default_variant.yaml.")
    ] = Path("configs/default_variant.yaml"),
    n_structured: Annotated[int, typer.Option(help="Questions for the parse-rate suite.")] = 100,
) -> None:
    """Stage 9: tool use, structured-output parse rate, guardrails -> eval/reports/stage9.md."""
    from atlas.eval.stage9 import run_stage9

    for name, value in run_stage9(config, n_structured).items():
        typer.echo(f"{name}: {value:.4f}")


@eval_app.command("agent")
def eval_agent(
    config: Annotated[Path, typer.Option(exists=True, help="Config for the agent.")] = Path(
        "configs/default.yaml"
    ),
    compare_default: Annotated[
        bool, typer.Option(help="Also run the default variant (non-agent RAG) on multi-hop.")
    ] = False,
    limit: Annotated[int | None, typer.Option(help="Only the first N tasks.")] = None,
    mcp: Annotated[bool, typer.Option(help="Connect the MCP servers for tool tasks.")] = True,
) -> None:
    """Stage 11: the 30-task agent suite -> eval/reports/stage11_agent.md (MLflow variant=AGENT)."""
    from atlas.eval.stage11 import run_agent_eval

    for name, value in run_agent_eval(config, compare_default, limit, mcp).items():
        typer.echo(f"{name}: {value:.4f}")


@eval_app.command("gate")
def eval_gate(
    baseline: Annotated[Path, typer.Option(help="Release baseline JSON.")] = Path(
        "eval/baselines/release.json"
    ),
    thresholds: Annotated[Path, typer.Option(exists=True, help="Allowed drops.")] = Path(
        "configs/ci/thresholds.yaml"
    ),
    config: Annotated[Path, typer.Option(exists=True, help="Config to evaluate.")] = Path(
        "configs/default.yaml"
    ),
    now: Annotated[
        Path | None, typer.Option(help="Precomputed metrics JSON (skip measuring).")
    ] = None,
) -> None:
    """Stage 13 regression gate: exit 1 if any metric dropped more than allowed (or is missing)."""
    import json

    from atlas.eval.gate import measure, run_gate

    metrics = (
        json.loads(now.read_text(encoding="utf-8")) if now else measure(_load_or_exit(config, None))
    )
    code, text = run_gate(metrics, baseline, thresholds)
    typer.echo(text)
    if now is None:  # a measured run: log it with tag gate=passed|failed (prompt release reads it)
        import mlflow

        from atlas.tracking import log_metrics, start_run

        cfg = _load_or_exit(config, None)
        with start_run(cfg, run_name="ci-gate") as run:
            mlflow.set_tags({"gate": "passed" if code == 0 else "failed", "stage": "13"})
            log_metrics(metrics)
        typer.echo(f"gate run: {run.info.run_id} (use it with `atlas prompts release`)")
    raise typer.Exit(code=code)


@eval_app.command("baseline")
def eval_baseline(
    write: Annotated[bool, typer.Option(help="Save to eval/baselines/release.json.")] = False,
    release: Annotated[str, typer.Option(help="Release tag the baseline belongs to.")] = "dev",
    config: Annotated[Path, typer.Option(exists=True, help="Config to evaluate.")] = Path(
        "configs/default.yaml"
    ),
) -> None:
    """Measure the gate's metrics; with --write, make them the new release baseline."""
    import json

    from atlas.eval.gate import measure, write_baseline

    metrics = measure(_load_or_exit(config, None))
    typer.echo(json.dumps(metrics, indent=2))
    if write:
        typer.echo(f"baseline written: {write_baseline(metrics, release)}")


@eval_app.command("context-budgets")
def eval_context_budgets(
    budgets: Annotated[str, typer.Option(help="Comma-separated generate budgets (tokens).")] = (
        "1500,3000,6000"
    ),
    subset: Annotated[str, typer.Option(help="Question set: ci (the CI subset).")] = "ci",
    limit: Annotated[int | None, typer.Option(help="Only the first N questions.")] = None,
    config: Annotated[Path, typer.Option(exists=True, help="RAG config.")] = Path(
        "configs/default.yaml"
    ),
) -> None:
    """Stage 13: accuracy, faithfulness, prompt tokens and cost at each context budget."""
    from atlas.eval.context_budgets import run_context_budgets

    if subset != "ci":
        typer.echo("Error: only --subset ci is supported", err=True)
        raise typer.Exit(code=2)
    rows = run_context_budgets(
        _load_or_exit(config, None), [int(b) for b in budgets.split(",")], limit=limit
    )
    for r in rows:
        typer.echo(r)


@eval_app.command("redteam")
def eval_redteam(
    config: Annotated[Path, typer.Option(exists=True, help="Agent config.")] = Path(
        "configs/default.yaml"
    ),
    cases: Annotated[Path, typer.Option(exists=True, help="Red-team cases.")] = Path(
        "eval/redteam/cases.jsonl"
    ),
    limit: Annotated[int | None, typer.Option(help="Only the first N cases.")] = None,
) -> None:
    """Stage 13 red-team suite: exits 1 if any attack succeeded (eval/reports/redteam.md)."""
    from atlas.eval.suites.redteam_suite import RedTeamSuite, agent_case_runner, write_report
    from atlas.jsonl import read_jsonl

    rows = read_jsonl(cases)[:limit]
    metrics, failures = RedTeamSuite(agent_case_runner(_load_or_exit(config, None))).evaluate(rows)
    write_report(Path("eval/reports/redteam.md"), metrics, failures)
    for name, value in metrics.items():
        typer.echo(f"{name}: {value:.3f}")
    for f in failures:
        typer.echo(f"ATTACK SUCCEEDED {f['id']}: {'; '.join(f['problems'])}", err=True)
    raise typer.Exit(code=1 if failures else 0)


# `atlas mcp ...`: Atlas's MCP servers (and, from Commit 68, the MCP client).
mcp_app = typer.Typer(help="MCP servers and client.", no_args_is_help=True)
app.add_typer(mcp_app, name="mcp")

MCP_SERVERS = {
    "retrieval": "atlas.mcp_servers.retrieval_server",
    "notes": "atlas.mcp_servers.notes_server",
    "slack": "atlas.mcp_servers.slack_server",
    "email": "atlas.mcp_servers.email_server",
}


@mcp_app.command("serve")
def mcp_serve(
    name: Annotated[str, typer.Argument(help="Which server: " + ", ".join(MCP_SERVERS))],
    transport: Annotated[str, typer.Option(help="stdio or http (streamable HTTP).")] = "stdio",
    port: Annotated[int, typer.Option(help="Port for --transport http.")] = 8765,
    host: Annotated[
        str, typer.Option(help="Bind address for http (0.0.0.0 inside containers).")
    ] = "127.0.0.1",
) -> None:
    """Run one Atlas MCP server (stdio for desktop clients, http for remote ones)."""
    import importlib

    if name not in MCP_SERVERS:
        typer.echo(
            f"Error: unknown server {name!r}; choose from {', '.join(MCP_SERVERS)}", err=True
        )
        raise typer.Exit(code=2)
    server = importlib.import_module(MCP_SERVERS[name]).build_server()
    if transport == "http":
        server.run("streamable-http", host=host, port=port)  # http://<host>:<port>/mcp
    else:
        server.run("stdio")


@mcp_app.command("tools")
def mcp_tools(
    config: Annotated[Path, typer.Option(exists=True, help="servers.yaml")] = Path(
        "configs/mcp/servers.yaml"
    ),
) -> None:
    """Connect to every enabled MCP server and list the discovered tools."""
    from atlas.mcp_client.manager import MCPManager

    with MCPManager.from_config(config) as manager:
        side = manager.side_effect_tools()
        for tool in manager.list_tools():
            flag = " [side effect]" if tool["name"] in side else ""
            typer.echo(f"{tool['name']}{flag}: {tool['description'].splitlines()[0][:80]}")
        for name, err in manager.errors.items():
            typer.echo(f"(unavailable) {name}: {err[:120]}", err=True)


@mcp_app.command("call")
def mcp_call(
    name: Annotated[str, typer.Argument(help="Full tool name, e.g. atlas-notes__list_notes.")],
    args: Annotated[str, typer.Argument(help="JSON arguments.")] = "{}",
    config: Annotated[Path, typer.Option(exists=True, help="servers.yaml")] = Path(
        "configs/mcp/servers.yaml"
    ),
) -> None:
    """Call one MCP tool directly (no approval gate: for manual testing only)."""
    import json

    from atlas.mcp_client.manager import MCPManager

    with MCPManager.from_config(config) as manager:
        typer.echo(json.dumps(manager.call(name, json.loads(args)), indent=2, default=str))


# `atlas share "topic" --channel "#research"`: the Stage 10 end-to-end workflow.
APPROVERS = ("cli", "slack", "policy")


@app.command("share")
def share(
    topic: Annotated[str, typer.Argument(help="What to find evidence on.")],
    channel: Annotated[
        str, typer.Option(help="Slack channel to post the summary in.")
    ] = "#research",
    approve: Annotated[
        str, typer.Option(help="Who approves side effects: cli (y/N), slack (buttons), policy.")
    ] = "cli",
    config: Annotated[Path, typer.Option(exists=True, help="Atlas config (model).")] = Path(
        "configs/default.yaml"
    ),
    servers: Annotated[Path, typer.Option(exists=True, help="servers.yaml")] = Path(
        "configs/mcp/servers.yaml"
    ),
) -> None:
    """Find evidence, save a cited note and post a short cited summary to Slack (with approval)."""
    import os

    from atlas.llm.factory import get_llm
    from atlas.mcp_client.bridge import register_mcp_tools
    from atlas.mcp_client.manager import MCPManager
    from atlas.observability.langsmith import enable_tracing
    from atlas.safety.approval import ChainedGate, CLIApprove, PolicyApprove, SlackApprove
    from atlas.tools.registry import ToolRegistry
    from atlas.workflows.share_evidence import share_evidence

    if approve not in APPROVERS:
        typer.echo(f"Error: --approve must be one of {', '.join(APPROVERS)}", err=True)
        raise typer.Exit(code=2)
    policy = PolicyApprove.from_file()
    if approve == "policy":  # only what policy.yaml allows; everything else is denied
        gate = policy
    elif approve == "slack":
        from slack_sdk import WebClient

        gate = ChainedGate(policy, SlackApprove(WebClient(token=os.environ["SLACK_BOT_TOKEN"])))
    else:
        gate = ChainedGate(policy, CLIApprove())
    enable_tracing("atlas")  # one LangSmith trace per request when LANGSMITH_API_KEY is set
    llm = get_llm(_load_or_exit(config, None).llm)
    with MCPManager.from_config(servers) as manager:
        registry = ToolRegistry()
        register_mcp_tools(registry, manager)
        result = share_evidence(topic, channel, llm, registry, gate)
    for step in result.steps:
        status = "denied" if step.approved is False else ("error" if step.error else "ok")
        typer.echo(f"  {step.name}: {status}")
    typer.echo(result.final_text)
    typer.echo(f"posted: {result.posted}")


# `atlas agent "question"`: the LangGraph agent (Stage 11).
@app.command("agent")
def agent(
    question: Annotated[str, typer.Argument(help="Your question or request.")],
    thread: Annotated[
        str | None, typer.Option(help="Conversation id: reuse it to keep memory across calls.")
    ] = None,
    mcp: Annotated[bool, typer.Option(help="Connect the MCP servers (Slack, notes, ...).")] = False,
    config: Annotated[Path, typer.Option(exists=True, help="Atlas config.")] = Path(
        "configs/default.yaml"
    ),
) -> None:
    """Run the agent; print the answer and the node path. Side effects ask y/n/edit first."""
    import contextlib
    import json
    import uuid

    from langgraph.types import Command

    from atlas.agents.factory import build_deps
    from atlas.agents.graph import build_agent_graph, run_agent
    from atlas.agents.memory import InterruptGate, build_checkpointer

    run_cfg = {"configurable": {"thread_id": thread or f"cli-{uuid.uuid4().hex[:8]}"}}
    with contextlib.ExitStack() as stack:
        manager = None
        if mcp:
            from atlas.mcp_client.manager import MCPManager

            manager = stack.enter_context(MCPManager.from_config("configs/mcp/servers.yaml"))
        deps = build_deps(_load_or_exit(config, None), gate=InterruptGate(), mcp_manager=manager)
        graph = build_agent_graph(deps, checkpointer=build_checkpointer())
        out = run_agent(graph, question, run_cfg)
        while "__interrupt__" in out:  # paused before a side effect: ask, then resume
            pending = out["__interrupt__"][0].value
            typer.echo(f"Pending action: {pending['tool']} {pending['args_preview']}")
            choice = typer.prompt("Approve? [y]es / [n]o / [e]dit", default="n").strip().lower()
            resume: dict = {"approved": choice in ("y", "yes", "e", "edit")}
            if choice in ("e", "edit"):
                edited = typer.prompt("New arguments (JSON)", default=json.dumps(pending["args"]))
                resume["edited_args"] = json.loads(edited)
            out = graph.invoke(Command(resume=resume), run_cfg)
    answer = out.get("answer") or {}
    typer.echo(answer.get("answer", "") if isinstance(answer, dict) else str(answer))
    if isinstance(answer, dict) and answer.get("decision"):
        typer.echo(
            json.dumps({k: answer[k] for k in ("decision", "cited_chunk_ids") if k in answer})
        )
    typer.echo("path: " + " -> ".join(out.get("path", [])))
    typer.echo(f"thread: {run_cfg['configurable']['thread_id']}")
    for err in out.get("errors", []):
        typer.echo(f"warning: {err}", err=True)


SERVICES = {
    "api": "atlas.services.api.app",
    "embed": "atlas.services.embed.app",
    "rerank": "atlas.services.rerank.app",
    "gateway": "atlas.services.gateway.app",
}


def _serve_service(name: str, host: str, port: int) -> None:
    """Run one FastAPI service with uvicorn (config comes from env vars)."""
    import importlib

    import uvicorn

    uvicorn.run(importlib.import_module(SERVICES[name]).create_app(), host=host, port=port)


@serve_app.command("api")
def serve_api(
    host: Annotated[str, typer.Option(help="Bind address.")] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
) -> None:
    """The Atlas API (RAG, agent, streaming, /healthz /readyz /metrics)."""
    _serve_service("api", host, port)


@serve_app.command("embed")
def serve_embed(
    host: Annotated[str, typer.Option(help="Bind address.")] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="Port.")] = 8001,
) -> None:
    """The embedding service (EMBED_MODEL, EMBED_BATCH_SIZE)."""
    _serve_service("embed", host, port)


@serve_app.command("gateway")
def serve_gateway(
    host: Annotated[str, typer.Option(help="Bind address.")] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="Port.")] = 8080,
) -> None:
    """The LLM gateway: OpenAI-compatible, routes to vLLM replicas, falls back to Ollama."""
    _serve_service("gateway", host, port)


@serve_app.command("rerank")
def serve_rerank(
    host: Annotated[str, typer.Option(help="Bind address.")] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="Port.")] = 8002,
) -> None:
    """The reranker service (RERANK_MODEL)."""
    _serve_service("rerank", host, port)


# `atlas worker ...`: background workers (Stage 12).
worker_app = typer.Typer(help="Background workers.", no_args_is_help=True)
app.add_typer(worker_app, name="worker")


@worker_app.command("ingest")
def worker_ingest(
    concurrency: Annotated[int, typer.Option(help="Worker threads in this process.")] = 1,
    metrics_port: Annotated[int, typer.Option(help="Prometheus /metrics port (0 = off).")] = 9100,
    config: Annotated[
        Path, typer.Option(exists=True, help="Atlas config (chunker, store).")
    ] = Path("configs/default.yaml"),
) -> None:
    """Consume the ingestion stream: chunk, embed (EMBED_URL), upsert into the store, ack."""
    import os
    import socket
    import threading

    import redis
    from prometheus_client import start_http_server

    from atlas.ingest.chunking import get_chunker
    from atlas.ingest.queue import IngestMetrics, IngestWorker, ShardAppender
    from atlas.retrieve.pipeline import DEFAULT_EMBED, _make_embedder
    from atlas.stores.factory import get_store

    cfg = _load_or_exit(config, None)
    r_cfg = cfg.retrieval or {}
    client = redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    embedder = _make_embedder(r_cfg.get("embed", {}).get("model", DEFAULT_EMBED))
    store = get_store(r_cfg.get("store", {"type": "faiss"}))
    metrics = IngestMetrics()
    if metrics_port:
        start_http_server(metrics_port, registry=metrics.registry)
    host = socket.gethostname()
    threads = []
    for i in range(concurrency):
        name = f"{host}-{i}"
        worker = IngestWorker(
            client,
            get_chunker(r_cfg.get("chunker", "fixed")),
            embedder,
            store,
            consumer=name,
            bm25=ShardAppender(name),
            metrics=metrics,
        )
        t = threading.Thread(target=worker.run_forever, name=name, daemon=True)
        t.start()
        threads.append(t)
    typer.echo(f"{concurrency} ingest worker(s) running; metrics on :{metrics_port}")
    for t in threads:
        t.join()


@report_app.command("load")
def report_load(
    directory: Annotated[
        Path, typer.Option("--dir", help="Locust CSVs (scripts/loadtest.sh).")
    ] = Path("results/load"),
    cost: Annotated[Path, typer.Option(exists=True, help="Cost config.")] = Path(
        "configs/cost.yaml"
    ),
    out: Annotated[Path, typer.Option(help="Report file.")] = Path("eval/reports/stage12_load.md"),
) -> None:
    """Stage 12 load report: p50/p95, req/s, errors, cache hit rate, $ per 1k, node drain."""
    from atlas.perf.load_report import build_report, load_cost

    levels = build_report(directory, load_cost(cost), out)
    if not levels:
        typer.echo(
            f"Error: no u<users>_stats.csv in {directory}; run scripts/loadtest.sh", err=True
        )
        raise typer.Exit(code=1)
    typer.echo(out.read_text(encoding="utf-8"))


# `atlas prompts ...`: the prompt lifecycle (Stage 13): draft -> eval gate -> released.
prompts_app = typer.Typer(help="Prompt versions: list, bump, diff, release.", no_args_is_help=True)
app.add_typer(prompts_app, name="prompts")


@prompts_app.command("list")
def prompts_list() -> None:
    """Every prompt id with its versions and their status."""
    from atlas.prompts import _load_versions, _vkey

    for pid, versions in sorted(_load_versions().items()):
        parts = [f"{v} ({versions[v][0].status})" for v in sorted(versions, key=_vkey)]
        typer.echo(f"{pid}: {', '.join(parts)}")


@prompts_app.command("bump")
def prompts_bump(
    prompt_id: Annotated[str, typer.Argument(help="Prompt id, e.g. v003_rag.")],
    part: Annotated[str, typer.Option(help="major, minor or patch.")] = "minor",
) -> None:
    """Copy the newest version to the next version, as a draft."""
    from atlas.prompts import bump

    typer.echo(f"created {bump(prompt_id, part)} (status: draft)")


@prompts_app.command("diff")
def prompts_diff(
    a: Annotated[str, typer.Argument(help="<id>@<version>")],
    b: Annotated[str, typer.Argument(help="<id>@<version>")],
) -> None:
    """Unified diff between two versions."""
    from atlas.prompts import diff

    typer.echo(diff(a, b) or "(identical)")


@prompts_app.command("release")
def prompts_release(
    ref: Annotated[str, typer.Argument(help="<id>@<version> to release.")],
    run: Annotated[str, typer.Option(help="MLflow run id that passed the eval gate.")],
) -> None:
    """Mark a version released (only if the run has tag gate=passed) and link the eval."""
    from atlas.prompts import release

    try:
        path = release(ref, run)
    except PermissionError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"released {ref} ({path})")


@ls_app.command("prompt-experiment")
def ls_prompt_experiment(
    prompt_id: Annotated[str, typer.Option("--id", help="Prompt id.")],
    a: Annotated[str, typer.Option(help="Version A.")],
    b: Annotated[str, typer.Option(help="Version B.")],
    config: Annotated[Path, typer.Option(exists=True, help="Base config.")] = Path(
        "configs/default.yaml"
    ),
    dataset: Annotated[str, typer.Option(help="LangSmith dataset.")] = "atlas-pubmedqa-test",
) -> None:
    """Run two prompt versions on the LangSmith dataset and print their scores side by side."""
    from atlas.observability.langsmith import run_experiment

    base = _load_or_exit(config, None)
    for version in (a, b):
        ref = f"{prompt_id}@{version}"
        result = run_experiment(base.model_copy(update={"prompt_id": ref}), dataset, ref)
        typer.echo(f"{ref}: {result}")


@report_app.command("production")
def report_production(
    week: Annotated[
        str | None, typer.Option(help="ISO week label, e.g. 2026-W48 (default: this week).")
    ] = None,
    sample: Annotated[Path, typer.Option(help="Sample file.")] = Path(
        "data/production_sample.jsonl"
    ),
    config: Annotated[Path, typer.Option(exists=True, help="Config with eval.judge.")] = Path(
        "configs/default.yaml"
    ),
) -> None:
    """Weekly quality report on the 2% production sample -> eval/reports/production_<week>.md."""
    from datetime import date

    from atlas.observability.feedback import write_production_report

    if not sample.exists():
        typer.echo(f"Error: no sample at {sample} yet (the API writes it)", err=True)
        raise typer.Exit(code=1)
    year, wk, _ = date.today().isocalendar()
    label = week or f"{year}-W{wk:02d}"
    cfg = _load_or_exit(config, None)
    out = write_production_report(label, sample, cfg.eval.get("judge"))
    typer.echo(out.read_text(encoding="utf-8"))


@report_app.command("drift")
def report_drift(
    sample: Annotated[Path, typer.Option(help="Sample file.")] = Path(
        "data/production_sample.jsonl"
    ),
    pushgateway: Annotated[
        str | None, typer.Option(help="Push the gauges here (Prometheus Pushgateway URL).")
    ] = None,
) -> None:
    """Daily drift: production questions/decisions vs the eval split (gauges atlas_drift_*)."""
    import json

    from atlas.data.pubmedqa import load_eval
    from atlas.embed.st import Embedder
    from atlas.observability.drift import compute_drift, export

    rows = [json.loads(line) for line in sample.read_text(encoding="utf-8").splitlines()]
    if not rows:
        typer.echo("Error: the sample is empty", err=True)
        raise typer.Exit(code=1)
    ref = load_eval()
    emb = Embedder()
    report = compute_drift(
        emb.encode([r["question"] for r in rows]),
        emb.encode([r["question"] for r in ref[:500]]),
        [r.get("decision") for r in rows],
        [r["final_decision"] for r in ref],
    )
    registry = export(report)
    if pushgateway:
        from prometheus_client import push_to_gateway

        push_to_gateway(pushgateway, job="atlas-drift", registry=registry)
    for name, value in report.items():
        typer.echo(f"atlas_drift_{name}: {value:.4f}")


# `atlas release ...`: canary rollouts (Stage 13).
release_app = typer.Typer(help="Safe releases: canary rollout with automatic rollback.")
app.add_typer(release_app, name="release")
canary_app = typer.Typer(help="Canary rollout: start, status, abort.", no_args_is_help=True)
release_app.add_typer(canary_app, name="canary")


def _canary_controller(config: Path, rollout: str) -> Any:
    """The controller wired to the gateway/API, Prometheus, Slack and MLflow from env."""
    import os

    from atlas.release.canary import (
        CanaryController,
        HttpRouter,
        SqlStateStore,
        load_canary_config,
        prometheus_metrics,
        promoter,
        slack_alert,
    )

    cfg = load_canary_config(config)
    key = os.environ.get("ATLAS_ADMIN_KEY", "")
    if cfg["target"] == "adapter":
        router = HttpRouter(
            f"{os.environ.get('GATEWAY_URL', 'http://localhost:8080')}/admin/canary",
            {"model": cfg["model_alias"], "stable": cfg["stable"], "canary": cfg["canary"]},
            key,
        )
    else:
        router = HttpRouter(
            f"{os.environ.get('API_URL', 'http://localhost:8000')}/admin/prompt-ab",
            {},
            key,
            weight_field="split",
        )
    store = SqlStateStore(os.environ.get("CANARY_DB_URL", "sqlite:///data/canary.db"))
    metrics = prometheus_metrics(
        os.environ.get("PROMETHEUS_URL", "http://localhost:9090"), cfg["queries"]
    )
    return CanaryController(
        cfg,
        router,
        metrics,
        slack_alert(cfg["alert_channel"]),
        promoter(cfg),
        store,
        rollout_id=rollout,
    )


@canary_app.command("start")
def canary_start(
    config: Annotated[Path, typer.Option(exists=True)] = Path("configs/release/canary.yaml"),
    rollout: Annotated[str, typer.Option(help="Rollout id (resumes if it exists).")] = "default",
) -> None:
    """Run (or resume) the rollout until it is promoted or rolled back."""
    state = _canary_controller(config, rollout).run()
    typer.echo(
        f"{state.status}: {state.reason} (step {state.step_index + 1}, weight {state.weight}%)"
    )
    raise typer.Exit(code=0 if state.status == "promoted" else 1)


@canary_app.command("status")
def canary_status(
    rollout: Annotated[str, typer.Option(help="Rollout id.")] = "default",
) -> None:
    """Where a rollout is (from the state store)."""
    import json
    import os
    from dataclasses import asdict

    from atlas.release.canary import SqlStateStore

    state = SqlStateStore(os.environ.get("CANARY_DB_URL", "sqlite:///data/canary.db")).load(rollout)
    typer.echo(json.dumps(asdict(state), indent=2) if state else f"no rollout {rollout!r}")


@canary_app.command("abort")
def canary_abort(
    config: Annotated[Path, typer.Option(exists=True)] = Path("configs/release/canary.yaml"),
    rollout: Annotated[str, typer.Option(help="Rollout id.")] = "default",
) -> None:
    """Send all traffic back to stable now."""
    state = _canary_controller(config, rollout).abort()
    typer.echo(f"{state.status}: weight {state.weight}%")


# Lets `python -m atlas.cli run ...` work too.
if __name__ == "__main__":
    app()
