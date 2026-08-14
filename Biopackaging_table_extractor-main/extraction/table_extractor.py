"""Table extraction via Docling (default RapidOCR / onnxruntime)."""

from pathlib import Path
from typing import List

import pandas as pd
from docling.document_converter import DocumentConverter
from docling_core.types.doc.document import TableItem


class TableExtractor:
    """Extract tables from scientific PDFs using Docling defaults."""

    def __init__(self, converter=None):
        self.converter = converter or DocumentConverter()

    def extract_tables(self, pdf_path: str) -> List[pd.DataFrame]:
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(pdf_path)

        result = self.converter.convert(str(pdf_path))
        doc = result.document

        tables: List[pd.DataFrame] = []

        for item in doc.iterate_items():
            obj = item[0]
            if not isinstance(obj, TableItem):
                continue
            try:
                df = obj.export_to_dataframe(doc)
                if df is not None and not df.empty:
                    tables.append(df)
            except Exception as e:
                print(f"[WARN] table ignoree: {e}")

        return tables
