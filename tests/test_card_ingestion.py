"""Run with PySpark and Java installed: python -m unittest discover -s tests."""

import ast
import csv
import tempfile
import unittest
from pathlib import Path

from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[1]


def run_card_cells(path, names, context):
    """Execute the notebook's card transformations without Databricks job setup."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.ImportFrom)
            and node.module in {"pyspark.sql.functions", "pyspark.sql.types"}
        )
        or (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)
        )
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), context)


class CardIngestionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("card-ingestion-regression")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_sensitive_fields_excluded_and_silver_attributes_preserved(self):
        fields = [
            "id",
            "client_id",
            "card_brand",
            "card_type",
            "card_number",
            "expires",
            "cvv",
            "has_chip",
            "num_cards_issued",
            "credit_limit",
            "acct_open_date",
            "year_pin_last_changed",
            "card_on_dark_web",
        ]
        records = [
            [
                1,
                10,
                "Visa",
                "Credit",
                "4111111111111111",
                "12/2030",
                "123",
                "YES",
                2,
                "$1,500.00",
                "01/2020",
                2024,
                "No",
            ],
            [
                2,
                20,
                "Mastercard",
                "Debit",
                "",
                "11/2031",
                "",
                "NO",
                1,
                "$250.00",
                "02/2021",
                2023,
                "No",
            ],
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cards.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(fields)
                writer.writerows(records)

            for tree in ("solution", "src"):
                with self.subTest(tree=tree):
                    notebooks = ROOT / tree / "data_ingestion" / "notebooks"
                    context = {"spark": self.spark, "cards_path": path.as_uri()}
                    run_card_cells(
                        notebooks / "load_landing_to_bronze.py",
                        {"cards_schema", "read_csv_with_audit", "cards_bronze_df"},
                        context,
                    )
                    bronze = context["cards_bronze_df"]
                    self.assertEqual(
                        set(bronze.columns),
                        (set(fields) - {"card_number", "cvv"})
                        | {"_ingest_ts", "_ingest_date", "_source_file"},
                    )
                    rows = bronze.orderBy("id").collect()
                    self.assertEqual(len(rows), 2)
                    for row, record in zip(rows, records, strict=True):
                        for name, value in zip(fields, record, strict=True):
                            if name not in {"card_number", "cvv"}:
                                self.assertEqual(row[name], value)
                        self.assertIsNotNone(row["_ingest_ts"])
                        self.assertIsNotNone(row["_ingest_date"])
                        self.assertTrue(row["_source_file"].endswith("/cards.csv"))

                    context["cards_bz"] = bronze
                    run_card_cells(
                        notebooks / "load_bronze_to_silver.py", {"silver_cards"}, context
                    )
                    silver = context["silver_cards"].orderBy("card_id").collect()
                    self.assertEqual([row.card_id for row in silver], [1, 2])
                    self.assertEqual([row.client_id for row in silver], [10, 20])
                    self.assertEqual([row.card_brand for row in silver], ["VISA", "MASTERCARD"])
                    self.assertEqual([row.has_chip_bool for row in silver], [True, False])
                    self.assertEqual(
                        [str(row.credit_limit_decimal) for row in silver], ["1500.00", "250.00"]
                    )


if __name__ == "__main__":
    unittest.main()
