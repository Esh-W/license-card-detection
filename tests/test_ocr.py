import unittest
from unittest.mock import patch

import numpy as np

from src.ocr import _date_in, extract_fields


class DateExtractionTests(unittest.TestCase):
    def test_date_with_separators(self):
        self.assertEqual(_date_in("16.11.1994"), "16/11/1994")
        self.assertEqual(_date_in("05/02/2024"), "05/02/2024")

    def test_date_without_separators(self):
        self.assertEqual(_date_in("16111994"), "16/11/1994")

    def test_invalid_date_is_rejected(self):
        self.assertIsNone(_date_in("32132024"))
        self.assertIsNone(_date_in("1611994"))

    def test_extract_fields_from_digit_only_dates(self):
        results = [
            ([], "5", 0.99),
            ([], "B1234567", 0.99),
            ([], "1,2", 0.99),
            ([], "DOE", 0.99),
            ([], "JOHN", 0.99),
            ([], "3", 0.99),
            ([], "16111994", 0.99),
            ([], "4b", 0.99),
            ([], "05022034", 0.99),
        ]

        fields = extract_fields(results)["fields"]

        self.assertEqual(fields["date_of_birth"], "16/11/1994")
        self.assertEqual(fields["expiry_date"], "05/02/2034")

    @patch("src.ocr.run_ocr", return_value=[([], "16111994", 0.9)])
    def test_extract_fields_retries_invalid_date_in_label_region(self, run_ocr):
        results = [
            ([], "5", 0.99),
            ([], "B1234567", 0.99),
            ([], "1,2", 0.99),
            ([], "DOE", 0.99),
            ([], "JOHN", 0.99),
            ([[40, 40], [50, 40], [50, 50], [40, 50]], "3", 0.99),
            ([], "32132024", 0.99),
            ([], "4b", 0.99),
            ([], "05022034", 0.99),
        ]

        fields = extract_fields(results, np.zeros((100, 200), dtype=np.uint8))["fields"]

        self.assertEqual(fields["date_of_birth"], "16/11/1994")
        run_ocr.assert_called_once()


if __name__ == "__main__":
    unittest.main()
