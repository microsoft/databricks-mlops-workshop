"""Exercise notebook SQL boundaries with local Spark instead of a Databricks workspace."""

import ast
import tempfile
import unittest
from pathlib import Path

from pyspark.errors import ParseException
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

ROOT = Path(__file__).resolve().parents[1]


def notebook_nodes(tree, relative_path):
    path = ROOT / tree / relative_path
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body


def execute(nodes, context):
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<notebook cells>", "exec"), context)


class LocalFeatureFunctions:
    """Resolve the external UC function namespace to local test UDFs."""

    def __init__(self, spark, namespace):
        self.parser = spark._jsparkSession.sessionState().sqlParser()
        self.namespace = namespace

    def __getattr__(self, name):
        return getattr(F, name)

    def call_function(self, name, *columns):
        parts = self.parser.parseMultipartIdentifier(name)
        identifiers = [parts.apply(i) for i in range(parts.size())]
        if identifiers[:-1] != self.namespace:
            raise AssertionError(f"Function escaped its configured namespace: {identifiers}")
        return F.call_function(identifiers[-1], *columns)


class NotebookSqlSafetyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.warehouse = tempfile.TemporaryDirectory()
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("notebook-sql-safety")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.warehouse.dir", Path(cls.warehouse.name).as_uri())
            .getOrCreate()
        )
        cls.spark.sql(
            "CREATE TABLE card_features "
            "(card_id BIGINT, credit_limit DOUBLE, num_cards_issued INT) USING parquet "
            f"LOCATION '{(Path(cls.warehouse.name) / 'cards').as_uri()}'"
        )
        cls.spark.udf.register(
            "ff_is_night", lambda hour: hour is not None and (hour < 6 or hour >= 22), "boolean"
        )
        cls.spark.udf.register("ff_is_online", lambda chip: chip == "ONLINE TRANSACTION", "boolean")
        cls.spark.udf.register(
            "ff_is_high_risk_mcc",
            lambda mcc: mcc in (4829, 6051, 7995, 5967, 6011, 7801, 7802, 7994),
            "boolean",
        )
        for name in ("ff_amount_to_income_ratio", "ff_amount_to_credit_limit_ratio"):
            cls.spark.udf.register(
                name,
                lambda amount, denominator: (
                    abs(amount) / denominator
                    if amount is not None and denominator is not None and denominator > 0
                    else None
                ),
                "double",
            )

    @classmethod
    def tearDownClass(cls):
        cls.spark.sql("DROP TABLE IF EXISTS card_features")
        cls.spark.stop()
        cls.warehouse.cleanup()

    def test_feature_table_comments_cannot_be_redirected_by_widget_input(self):
        for tree in ("solution", "src"):
            with self.subTest(tree=tree):
                nodes = notebook_nodes(tree, "feature_engineering/notebooks/build_features.py")
                comments = [
                    node
                    for node in nodes
                    if (
                        isinstance(node, ast.Assign)
                        and any(
                            isinstance(target, ast.Name) and target.id == "CARD_COMMENTS"
                            for target in node.targets
                        )
                    )
                    or (
                        isinstance(node, ast.For)
                        and isinstance(node.iter, ast.Call)
                        and isinstance(node.iter.func, ast.Attribute)
                        and isinstance(node.iter.func.value, ast.Name)
                        and node.iter.func.value.id == "CARD_COMMENTS"
                    )
                ]
                context = {"spark": self.spark, "card_feature_table": "card_features"}
                execute(comments, context)
                expected = self.spark.catalog.listColumns("card_features")[0].description
                self.assertEqual(expected, "Primary key: unique card identifier.")

                context["card_feature_table"] = (
                    "card_features ALTER COLUMN card_id COMMENT 'redirected' --.card_features"
                )
                with self.assertRaises(ParseException):
                    execute(comments, context)
                self.assertEqual(
                    self.spark.catalog.listColumns("card_features")[0].description, expected
                )

    def test_serving_features_preserve_results_and_literal_function_namespace(self):
        catalog = "catalog-with-dashes"
        schema = "schema`with.dots"
        exploded = self.spark.createDataFrame(
            [(1, 0.9, 1, "7", None), (2, 0.1, 0, "7", None)],
            "transaction_id BIGINT, fraud_score DOUBLE, prediction INT, model_version STRING, "
            "scored_at TIMESTAMP",
        )
        gold = self.spark.createDataFrame(
            [
                (1, -40.0, 700, 200.0, 4000.0, 35, 2, 23, "ONLINE TRANSACTION", 4829, 1),
                (2, 10.0, 600, 0.0, None, 45, 1, 12, "CHIP TRANSACTION", 5411, 0),
            ],
            "transaction_id BIGINT, amount DOUBLE, credit_score INT, credit_limit DOUBLE, "
            "yearly_income DOUBLE, current_age INT, num_cards_issued INT, transaction_hour INT, "
            "use_chip STRING, mcc BIGINT, is_fraud INT",
        )
        for tree in ("solution", "src"):
            with self.subTest(tree=tree):
                nodes = notebook_nodes(tree, "monitoring/notebooks/process_serving_logs.py")
                transformations = [
                    node
                    for node in nodes
                    if isinstance(node, ast.Assign)
                    and any(
                        isinstance(target, ast.Name) and target.id in {"schema_fqn", "online"}
                        for target in node.targets
                    )
                ]
                context = {
                    "catalog_name": catalog,
                    "ml_schema": schema,
                    "F": LocalFeatureFunctions(self.spark, [catalog, schema]),
                    "exploded": exploded,
                    "gold_raw": gold,
                }
                execute(transformations, context)
                rows = context["online"].orderBy("transaction_id").collect()
                self.assertEqual(
                    [
                        (
                            row.is_night,
                            row.is_online,
                            row.is_high_risk_mcc,
                            row.amount_to_income_ratio,
                            row.amount_to_credit_limit_ratio,
                            row.is_fraud,
                        )
                        for row in rows
                    ],
                    [(True, True, True, 0.01, 0.2, 1), (False, False, False, None, None, 0)],
                )


if __name__ == "__main__":
    unittest.main()
