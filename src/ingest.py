"""Pull the Spain subset of Open Food Facts (food) into data/off_es.parquet.

Two sources, same output columns:
  hf   the full Hugging Face parquet export, read remotely with DuckDB (needs
       HF_TOKEN: anonymous requests get rate-limited, HTTP 429).
  api  a sample from the OFF search service (search.openfoodfacts.org), capped
       at 10,000 hits per query. Used when HF_TOKEN is not set.

Usage: python src/ingest.py [hf|api]
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

HF_URL = "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet"
API_URL = "https://search.openfoodfacts.org/search"
USER_AGENT = "GreenScanner-ESADE-student-project/0.1"
OUT = Path(__file__).resolve().parent.parent / "data" / "off_es.parquet"

COLUMNS = [
    "code", "product_name", "brands", "categories_tags", "food_groups_tags",
    "ingredients_tags", "ingredients_analysis_tags", "ingredients_from_palm_oil_n",
    "ingredients_n", "packaging_tags", "packaging_shapes_tags", "origins_tags", "labels_tags",
    "nutriscore_grade", "nova_group", "completeness",
    "environmental_score_grade", "environmental_score_score",
]


def from_hf() -> None:
    import duckdb

    con = duckdb.connect()
    con.sql("INSTALL httpfs; LOAD httpfs;")
    con.sql(f"CREATE SECRET hf (TYPE huggingface, TOKEN '{os.environ['HF_TOKEN']}')")
    con.sql(f"""
        COPY (
            SELECT
                code,
                -- first Spanish name, else first name of any language
                coalesce(
                    list_filter(product_name, lambda x: x.lang = 'es')[1].text,
                    product_name[1].text
                ) AS product_name,
                {", ".join(COLUMNS[2:])}
            FROM read_parquet('{HF_URL.replace("https://huggingface.co/", "hf://").replace("/resolve/main", "")}')
            WHERE list_contains(countries_tags, 'en:spain')
              AND NOT coalesce(obsolete, false)
        ) TO '{OUT}' (FORMAT parquet)
    """)


def search(query: str, pages: int) -> list[dict]:
    hits = []
    for page in range(1, pages + 1):
        params = urllib.parse.urlencode({
            "q": query, "page_size": 1000, "page": page,
            "fields": "code,product_name,product_name_es,brands,categories,labels,origins,"
                      "packagings,ingredients_analysis_tags,ingredients_n,nutriscore_grade,"
                      "nova_group,completeness,environmental_score_grade,"
                      "environmental_score_score",
        })
        req = urllib.request.Request(f"{API_URL}?{params}", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            batch = json.load(r)["hits"]
        hits += batch
        print(f"  page {page}: {len(batch)} products")
        if len(batch) < 1000:
            break
        time.sleep(1)  # be polite to the OFF servers
    return hits


def tags(h: dict, key: str) -> list[str]:
    v = h.get(key) or []
    return list(v) if isinstance(v, list) else [v]


def to_row(h: dict) -> dict:
    """Map a search hit onto the Hugging Face column names.

    The search index renamed its fields in Nov 2026 (categories_tags → categories,
    ecoscore_* → environmental_score_*; ecoscore_data is gone). Origins, packaging and
    labels now come from the product's own declared fields. Labels that ARE a score
    (Nutri-Score, Green-Score) are dropped so they cannot leak the answer.
    """
    packagings = h.get("packagings") or []
    brands = [b.split(":", 1)[-1] for b in tags(h, "brands")]  # "xx:dia" → "dia"
    labels = [t for t in tags(h, "labels")
              if not any(k in t for k in ("nutriscore", "green-score", "eco-score", "ecoscore"))]
    return {
        "code": h.get("code"),
        "product_name": h.get("product_name_es") or h.get("product_name"),
        "brands": ", ".join(brands),
        "categories_tags": tags(h, "categories"),
        "ingredients_analysis_tags": tags(h, "ingredients_analysis_tags"),
        "ingredients_n": h.get("ingredients_n"),
        "packaging_tags": [p["material"] for p in packagings if p.get("material")],
        "packaging_shapes_tags": [p["shape"] for p in packagings if p.get("shape")],
        "origins_tags": [o for o in tags(h, "origins") if o != "en:unknown"],
        "labels_tags": labels,
        "nutriscore_grade": h.get("nutriscore_grade"),
        "nova_group": h.get("nova_group"),
        "completeness": h.get("completeness"),
        "environmental_score_grade": h.get("environmental_score_grade"),
        "environmental_score_score": h.get("environmental_score_score"),
    }


def from_api() -> None:
    """2,000 products per grade (A–E) + 3,000 without a grade.

    One query per Green-Score grade: the search service ranks by relevance and
    stops at 10,000 hits, so a single "any grade" query returns only the rarest
    grades (A+ and F) and no B, C or D at all. A = a-plus + a, E = e + f
    (1,000 each), B/C/D 2,000 each. The classes are therefore balanced on
    purpose, not in their natural proportions: declared in LOG.md.
    """
    spain = 'countries:"en:spain"'
    hits = []
    for grade, pages in [("a-plus", 1), ("a", 1), ("b", 2), ("c", 2), ("d", 2), ("e", 1), ("f", 1)]:
        print(f"grade {grade}:")
        hits += search(f"{spain} AND environmental_score_grade:{grade}", pages=pages)
    print("products without a grade:")
    graded = "environmental_score_grade:(a-plus OR a OR b OR c OR d OR e OR f)"
    hits += search(f"{spain} AND NOT {graded}", pages=3)
    df = pd.DataFrame([to_row(h) for h in hits]).reindex(columns=COLUMNS)
    df.to_parquet(OUT)


def main() -> None:
    source = sys.argv[1] if len(sys.argv) > 1 else ("hf" if os.environ.get("HF_TOKEN") else "api")
    OUT.parent.mkdir(exist_ok=True)
    print(f"source: {source}")
    from_hf() if source == "hf" else from_api()
    print(f"wrote {len(pd.read_parquet(OUT)):,} Spanish products to {OUT}")


if __name__ == "__main__":
    main()
