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
            "fields": "code,product_name,product_name_es,brands,categories_tags,"
                      "nutriscore_grade,completeness,ecoscore_grade,ecoscore_score,ecoscore_data",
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


def to_row(h: dict) -> dict:
    """Map a search hit onto the Hugging Face column names.

    Only the *inputs* of the Green-Score are taken from ecoscore_data
    (declared origins, packaging materials, labels), never its sub-scores.
    """
    adj = (h.get("ecoscore_data") or {}).get("adjustments") or {}
    origins = (adj.get("origins_of_ingredients") or {}).get("origins_from_origins_field") or []
    packagings = (adj.get("packaging") or {}).get("packagings") or []
    brands = h.get("brands")
    return {
        "code": h.get("code"),
        "product_name": h.get("product_name_es") or h.get("product_name"),
        "brands": ", ".join(brands) if isinstance(brands, list) else brands,
        "categories_tags": h.get("categories_tags") or [],
        "packaging_tags": [p["material"] for p in packagings if p.get("material")],
        "packaging_shapes_tags": [p["shape"] for p in packagings if p.get("shape")],
        "origins_tags": [o for o in origins if o != "en:unknown"],
        "labels_tags": (adj.get("production_system") or {}).get("labels") or [],
        "nutriscore_grade": h.get("nutriscore_grade"),
        "completeness": h.get("completeness"),
        "environmental_score_grade": h.get("ecoscore_grade"),
        "environmental_score_score": h.get("ecoscore_score"),
    }


def from_api() -> None:
    spain = 'countries_tags:"en:spain"'
    print("products with a grade:")
    hits = search(f"{spain} AND ecoscore_grade:(a-plus OR a OR b OR c OR d OR e OR f)", pages=10)
    print("products without a grade:")
    hits += search(f"{spain} AND NOT ecoscore_grade:(a-plus OR a OR b OR c OR d OR e OR f)", pages=3)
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
