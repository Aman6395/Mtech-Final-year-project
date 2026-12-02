import json
import time
import logging
from pathlib import Path


from docling.chunking import HybridChunker

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
)
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)

from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend

logger = logging.getLogger(__name__)


def build_chunker(tokenizer_model: str, chunk_size: int, merge_peers: bool) -> HybridChunker:

    try:
        # Newer docling-core: pass a tokenizer object
        from docling_core.transforms.chunker.tokenizer.huggingface import (
            HuggingFaceTokenizer,
        )
        from transformers import AutoTokenizer

        tokenizer = HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained(tokenizer_model),
            max_tokens=chunk_size,
        )
        return HybridChunker(tokenizer=tokenizer, merge_peers=merge_peers)
    except ImportError:
        # Older docling-core: pass the model name and max_tokens directly
        return HybridChunker(
            tokenizer=tokenizer_model,
            max_tokens=chunk_size,
            merge_peers=merge_peers,
        )


class DocumentLoader:
    def __init__(
        self,
        chunk_size: int = 500,
        tokenizer_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        merge_peers: bool = True,
    ):
        pipeline_options = PdfPipelineOptions()

        pipeline_options.accelerator_options = AcceleratorOptions(
            device="cpu",
            num_threads=4,
        )

        # Keep OCR for scanned pages
        pipeline_options.do_ocr = True

        # Faster table extraction
        pipeline_options.do_table_structure = True
        pipeline_options.table_structure_options.mode = TableFormerMode.FAST

        self.converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(
                        pipeline_options=pipeline_options,
                        backend=PyPdfiumDocumentBackend,
                    )
                }
            )

        # Docling's native HybridChunker
        self.chunker = build_chunker(tokenizer_model, chunk_size, merge_peers)

    def _convert(self, file_path: str | Path):
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        if not path.is_file():
            raise ValueError(f"Expected a file, received: {path}")

        result = self.converter.convert(str(path))

        return result.document

    @staticmethod
    def _get_page_numbers(chunk) -> list[int]:
        """Sorted, unique page numbers covered by a chunk."""
        return sorted(
            {
                prov.page_no
                for doc_item in (chunk.meta.doc_items or [])
                for prov in (getattr(doc_item, "prov", []) or [])
                if getattr(prov, "page_no", None) is not None
            }
        )

    def load(self, file_path: str | Path) -> str:
        """Parse a document and return Markdown."""

        try:
            document = self._convert(file_path)
            markdown = document.export_to_markdown()

            if not markdown.strip():
                raise ValueError("No text extracted from document.")

            logger.info("Document parsed: %s", file_path)
            return markdown

        except Exception:
            logger.exception("Document parsing failed: %s", file_path)
            raise

    def process(
        self,
        file_path: str | Path,
        output_dir: str | Path = "data/processed",
    ) -> dict:
        """Parse, chunk and save a document."""

        path = Path(file_path)

        try:
            # # 1. Convert document
            # document = self._convert(path)

            # # 2. Export Markdown
            # markdown = document.export_to_markdown()

            # if not markdown.strip():
            #     raise ValueError("No text extracted from document.")

            # # 3. Generate HybridChunks
            # doc_chunks = list(self.chunker.chunk(document))
            
            # 1. PDF conversion
            start = time.perf_counter()
            document = self._convert(path)
            conversion_time = time.perf_counter() - start

            # 2. Markdown export
            start = time.perf_counter()
            markdown = document.export_to_markdown()
            markdown_time = time.perf_counter() - start

            if not markdown.strip():
                raise ValueError("No text extracted from document.")

            # 3. Hybrid chunking
            start = time.perf_counter()
            doc_chunks = list(self.chunker.chunk(document))
            chunking_time = time.perf_counter() - start

            print("\n--- Document Processing Benchmark ---")
            print(f"PDF conversion : {conversion_time:.2f} sec")
            print(f"Markdown export: {markdown_time:.2f} sec")
            print(f"Hybrid chunking: {chunking_time:.2f} sec")
            print(f"Total time     : {conversion_time + markdown_time + chunking_time:.2f} sec")
            print("--------------------------------------\n")


            # 4. Create output directory
            document_dir = Path(output_dir) / path.stem
            document_dir.mkdir(parents=True, exist_ok=True)

            # 5. Save parsed Markdown
            markdown_path = document_dir / "parsed.md"
            markdown_path.write_text(markdown, encoding="utf-8")

            # 6. Prepare chunk data
            chunks_data = []

            for index, chunk in enumerate(doc_chunks):
                page_numbers = self._get_page_numbers(chunk)

                chunks_data.append(
                    {
                        "chunk_index": index,
                        "text": self.chunker.contextualize(chunk),
                        "raw_text": chunk.text,
                        "headings": chunk.meta.headings or [],
                        "page_numbers": page_numbers,
                        "page_start": page_numbers[0] if page_numbers else None,
                        "page_end": page_numbers[-1] if page_numbers else None,
                    }
                )

            # 7. Save chunks
            chunks_path = document_dir / "chunks.json"

            output = {
                "source": path.name,
                "total_chunks": len(chunks_data),
                "chunker": "Docling HybridChunker",
                "chunks": chunks_data,
            }

            chunks_path.write_text(
                json.dumps(output, indent=4, ensure_ascii=False),
                encoding="utf-8",
            )

            logger.info(
                "Processed %s: %d chunks generated",
                path.name,
                len(chunks_data),
            )

            return {
                "source": path.name,
                "total_chunks": len(chunks_data),
                "markdown_path": str(markdown_path),
                "chunks_path": str(chunks_path),
            }

        except Exception:
            logger.exception("Document processing failed: %s", path)
            raise


