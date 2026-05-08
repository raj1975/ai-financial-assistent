"""
Data initialisation pipeline for the AI Finance Assistant.

Runs three steps in order:
  1. Fetch ticker CSVs  — S&P 500, Dow Jones 30, NASDAQ-100 from Wikipedia
  2. Fetch articles     — Financial education articles from Investopedia,
                          Bogleheads, SEC investor.gov (up to --max-articles)
  3. Build FAISS index  — Chunks + embeds articles into a searchable vector index

Usage:
    python init_data.py                        # full pipeline, sensible defaults
    python init_data.py --skip-indexes         # skip ticker CSV refresh
    python init_data.py --skip-articles        # skip article fetch (use existing)
    python init_data.py --skip-faiss           # skip index rebuild
    python init_data.py --max-articles 100     # limit article count (faster)
    python init_data.py --force                # force all steps even if files exist
"""
import sys
import argparse
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------
ROOT          = Path(__file__).parent
DATA_DIR      = ROOT / "src" / "data"
ARTICLES_PATH = DATA_DIR / "articles.json"
FAISS_DIR     = ROOT / "src" / "data" / "faiss_index"
SP500_CSV     = DATA_DIR / "sp500_tickers.csv"
DOW30_CSV     = DATA_DIR / "dow30_tickers.csv"
NASDAQ100_CSV = DATA_DIR / "nasdaq100_tickers.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _section(title: str) -> None:
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)


def _ok(msg: str) -> None:
    print(f"  [OK]  {msg}")


def _skip(msg: str) -> None:
    print(f"  [--]  {msg}")


def _fail(msg: str) -> None:
    print(f"  [!!]  {msg}")


# ---------------------------------------------------------------------------
# Step 1 — Ticker CSVs
# ---------------------------------------------------------------------------

def step_fetch_indexes(force: bool = False) -> bool:
    _section("Step 1 / 3 — Ticker Index CSVs")

    csvs = [SP500_CSV, DOW30_CSV, NASDAQ100_CSV]
    all_exist = all(p.exists() for p in csvs)

    if all_exist and not force:
        for p in csvs:
            _skip(f"{p.name} already exists ({p.stat().st_size // 1024} KB) — skipping")
        print("\n  Tip: pass --force to refresh from Wikipedia.")
        return True

    try:
        from src.data.fetch_indexes import main as fetch_indexes_main
        fetch_indexes_main()
        for p in csvs:
            if p.exists():
                import pandas as pd
                df = pd.read_csv(p)
                _ok(f"{p.name} — {len(df)} tickers saved")
            else:
                _fail(f"{p.name} was not created (fetch may have failed)")
        return True
    except Exception as exc:
        _fail(f"Ticker fetch failed: {exc}")
        log.exception("fetch_indexes error")
        return False


# ---------------------------------------------------------------------------
# Step 2 — Articles
# ---------------------------------------------------------------------------

def step_fetch_articles(max_articles: int = 500, delay: float = 1.5,
                        force: bool = False) -> bool:
    _section("Step 2 / 3 — Knowledge Base Articles")

    existing_count = 0
    if ARTICLES_PATH.exists():
        import json
        try:
            with open(ARTICLES_PATH) as f:
                existing_count = len(json.load(f))
        except Exception:
            existing_count = 0

    if existing_count >= max_articles and not force:
        _skip(
            f"articles.json already has {existing_count} articles "
            f"(target: {max_articles}). Skipping fetch."
        )
        print("  Tip: pass --force to re-fetch, or --max-articles N to raise the target.")
        return True

    if existing_count > 0:
        print(f"  Found {existing_count} existing articles. Fetching up to {max_articles} total…")
    else:
        print(f"  No existing articles found. Fetching up to {max_articles} articles…")
        print(f"  (delay between requests: {delay}s — estimated time: "
              f"~{int(max_articles * delay / 60)} min)")

    try:
        from src.data.fetch_articles import fetch_all
        fetch_all(max_articles=max_articles, delay=delay)

        import json
        with open(ARTICLES_PATH) as f:
            final_count = len(json.load(f))
        _ok(f"articles.json — {final_count} articles total")
        return True
    except Exception as exc:
        _fail(f"Article fetch failed: {exc}")
        log.exception("fetch_articles error")
        return False


# ---------------------------------------------------------------------------
# Step 3 — FAISS index
# ---------------------------------------------------------------------------

def step_build_index(force: bool = False) -> bool:
    _section("Step 3 / 3 — FAISS Vector Index")

    index_file = FAISS_DIR / "index.faiss"
    meta_file  = DATA_DIR / "metadata.json"

    if index_file.exists() and meta_file.exists() and not force:
        _skip(
            f"FAISS index already exists at {FAISS_DIR.relative_to(ROOT)} — skipping rebuild."
        )
        print("  Tip: pass --force to rebuild the index from current articles.")
        return True

    if not ARTICLES_PATH.exists():
        _fail(
            "articles.json not found. Run step 2 first (or pass --skip-faiss "
            "to build the index later)."
        )
        return False

    import json
    with open(ARTICLES_PATH) as f:
        docs = json.load(f)

    if not docs:
        _fail("articles.json is empty. Fetch articles first.")
        return False

    print(f"  Building index from {len(docs)} articles…")
    print("  (first run downloads the sentence-transformers model — may take a minute)")

    try:
        from src.rag.indexer import build_index
        build_index(docs)

        if index_file.exists():
            size_mb = index_file.stat().st_size / 1_048_576
            _ok(f"FAISS index built — {size_mb:.1f} MB at {FAISS_DIR.relative_to(ROOT)}")
        else:
            _fail("build_index() ran but index file not found. Check indexer logs.")
            return False
        return True
    except Exception as exc:
        _fail(f"Index build failed: {exc}")
        log.exception("build_index error")
        return False


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _print_summary(results: dict) -> None:
    _section("Summary")
    all_ok = True
    for step, ok in results.items():
        status = "[OK]" if ok else "[FAILED]"
        print(f"  {status}  {step}")
        if not ok:
            all_ok = False

    print()
    if all_ok:
        print("  All steps completed successfully.")
        print()
        print("  Start the app:")
        print("    streamlit run src/web_app/app.py")
        print()
        print("  Or run tests:")
        print("    pytest tests/ -v")
    else:
        print("  One or more steps failed. Check the log output above.")
        print("  You can re-run failed steps individually:")
        print("    python init_data.py --skip-indexes --skip-articles   # rebuild index only")
        print("    python init_data.py --skip-indexes --skip-faiss      # re-fetch articles only")
    print()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialise data for the AI Finance Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--skip-indexes", action="store_true",
        help="Skip downloading ticker CSVs (use existing files)",
    )
    parser.add_argument(
        "--skip-articles", action="store_true",
        help="Skip fetching knowledge base articles (use existing articles.json)",
    )
    parser.add_argument(
        "--skip-faiss", action="store_true",
        help="Skip building the FAISS vector index",
    )
    parser.add_argument(
        "--max-articles", type=int, default=500, metavar="N",
        help="Maximum number of articles to fetch (default: 500)",
    )
    parser.add_argument(
        "--delay", type=float, default=1.5, metavar="SEC",
        help="Seconds between HTTP requests during article fetch (default: 1.5)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force all steps to run even if output files already exist",
    )
    args = parser.parse_args()

    print()
    print("  AI Finance Assistant — Data Initialisation")
    print(f"  Working directory: {ROOT}")

    results = {}

    # Step 1
    if args.skip_indexes:
        _section("Step 1 / 3 — Ticker Index CSVs")
        _skip("Skipped (--skip-indexes)")
        results["Ticker CSVs"] = True
    else:
        results["Ticker CSVs"] = step_fetch_indexes(force=args.force)

    # Step 2
    if args.skip_articles:
        _section("Step 2 / 3 — Knowledge Base Articles")
        _skip("Skipped (--skip-articles)")
        results["Articles"] = True
    else:
        results["Articles"] = step_fetch_articles(
            max_articles=args.max_articles,
            delay=args.delay,
            force=args.force,
        )

    # Step 3
    if args.skip_faiss:
        _section("Step 3 / 3 — FAISS Vector Index")
        _skip("Skipped (--skip-faiss)")
        results["FAISS Index"] = True
    else:
        results["FAISS Index"] = step_build_index(force=args.force)

    _print_summary(results)

    # Exit with non-zero code if any step failed
    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
