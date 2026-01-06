from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime

from rich.console import Console

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings

from libs.core.logging import configure_logging
from libs.core.settings import settings
from libs.core.rag.pipeline import RAGPipeline


console = Console()


def _load_evalset(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def run(evalset_path: str) -> None:
    configure_logging(settings.log_level)

    p = Path(evalset_path)
    if not p.exists():
        raise FileNotFoundError(f"Evalset not found: {p}")

    rag = RAGPipeline()
    rag.warmup()

    rows = _load_evalset(p)
    console.print(f"[bold]Loaded {len(rows)} eval rows[/bold]")

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for r in rows:
        q = r["question"]
        gt = r.get("ground_truth", "")
        res = rag.answer(q)
        questions.append(q)
        answers.append(res.answer)
        contexts.append(res.contexts)
        ground_truths.append(gt)

    ds = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    llm = ChatOllama(model=settings.ollama_llm_model, base_url=settings.ollama_base_url, temperature=0)
    emb = OllamaEmbeddings(model=settings.ollama_embed_model, base_url=settings.ollama_base_url)

    result = evaluate(
        ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=emb,
    )

    out_dir = Path("outputs/eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ragas_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    console.print(f"[green]Saved evaluation results to[/green] {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluator", description="RAGAs evaluator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run evaluation")
    p_run.add_argument("--evalset", required=True)

    args = parser.parse_args()
    if args.cmd == "run":
        run(args.evalset)


if __name__ == "__main__":
    main()
