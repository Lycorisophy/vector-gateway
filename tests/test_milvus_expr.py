import unittest

from app.core.milvus_expr import build_structured_expr, combine_milvus_expr


class TestMilvusExpr(unittest.TestCase):
    def test_build_none_when_empty(self) -> None:
        self.assertIsNone(build_structured_expr())
        self.assertIsNone(build_structured_expr(category_exact="  "))

    def test_category_exact_escape(self) -> None:
        expr = build_structured_expr(category_exact="a'b\\c")
        self.assertEqual(expr, r"category == 'a\'b\\c'")

    def test_category_in(self) -> None:
        expr = build_structured_expr(category_in=["news", "book"])
        self.assertEqual(expr, "category in ['news', 'book']")

    def test_created_range(self) -> None:
        expr = build_structured_expr(created_at_gte=1, created_at_lte=9)
        self.assertEqual(expr, "created_at >= 1 and created_at <= 9")

    def test_combine(self) -> None:
        self.assertEqual(
            combine_milvus_expr("a == 1", "b > 2"),
            "(a == 1) and (b > 2)",
        )
        self.assertEqual(combine_milvus_expr("x", None), "x")
        self.assertEqual(combine_milvus_expr(None, "y"), "y")
        self.assertIsNone(combine_milvus_expr(None, None))


if __name__ == "__main__":
    unittest.main()
