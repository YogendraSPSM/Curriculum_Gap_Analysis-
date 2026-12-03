"""Verification script for Phase 1 final verification with CSTA Grade 5 standards PDF."""

import json
from rag.document_utils import extract_document_content
from rag.standards_parser import parse_standards_file
from rag.chunker import CourseChunker
from rag.rag_pipeline import AtlasRAGPipeline
from rag.retriever import AtlasCourseRetriever
import config

SAMPLE_COURSE_CONTENT = """
# Unit 1: Programming Fundamentals

## 1.1 Variables and Data Storage
In programming, variables serve as named containers for storing and modifying values during program execution.
Developers use variables to hold numerical values, strings, and boolean states.
You can compare variable values using relational operators (==, !=, >, <) to control decisions.
Modifying a variable through arithmetic operations or user input allows programs to maintain state, such as tracking a player's score or counting loop iterations.

## 1.2 Program Control and Sequences
Programs execute instructions in a predetermined sequence unless altered by control flow structures.
Conditional statements evaluate boolean conditions to branch execution, while loops enable repeated execution of code blocks.

# Unit 2: Code Quality and Maintenance

## 2.1 Systematic Debugging Strategies
Debugging is the iterative process of finding and resolving defects or unexpected behaviors in code.
Effective programmers employ systematic strategies rather than random guessing:
1. Hand-tracing variable values line by line.
2. Inserting print or logging statements to monitor program state.
3. Isolating problematic code sections using binary search debugging.
4. Testing boundary conditions and unexpected user inputs.

## 2.2 Documentation and Readability
Writing clear comments and external documentation ensures that other developers can understand the intent and structure of the software.

# Unit 3: Hardware, Systems and Networking

## 3.1 Wired and Wireless Networks
Computer networks connect devices to share information and resources.
Wired networks utilize physical transmission media such as copper twisted-pair ethernet cables or fiber optic strands, providing reliable high-throughput links.
Wireless networks use radio frequency signals (such as Wi-Fi and Bluetooth) through access points, enabling mobility and flexible device connectivity.
Both network types use routers and switches to direct packets across local and wide area networks.
"""

def main():
    print("=" * 80)
    print("PHASE 1 FINAL VERIFICATION WITH CSTA GRADE 5 STANDARDS")
    print("=" * 80)

    # 1. Parse CSTA PDF
    pdf_path = "data/uploads/csta_grade5_standards.pdf"
    print(f"\n--- 1. PARSING CSTA STANDARDS PDF: {pdf_path} ---")
    parse_result = parse_standards_file(pdf_path)
    print(f"Total Standards Parsed: {parse_result.total_parsed}")
    print(f"Total Unparsed Blocks: {len(parse_result.unparsed_blocks)}")
    assert parse_result.total_parsed == 19, f"Expected 19 standards, got {parse_result.total_parsed}"

    for idx, std in enumerate(parse_result.standards, 1):
        print(f"[{idx:02d}] {std.standard_id} | Page: {std.source_page:2d} | Concept: {std.concept} | Subconcept: {std.subconcept}")
        print(f"     Description: {std.description[:85]}...")
        if std.boundary_statement:
            print(f"     Boundary: {std.boundary_statement[:85]}...")

    # 2. Index Sample Multi-Section Course
    print("\n--- 2. INDEXING MULTI-SECTION SAMPLE COURSE ---")
    course_id = "csta_multi_section_course"
    pipeline = AtlasRAGPipeline()
    # Configure chunker with chunk_size=150 tokens so each section becomes its own chunk
    pipeline.chunker = CourseChunker(chunk_size=150, chunk_overlap=25, tokenizer=pipeline.embedding_engine.tokenizer)

    ingest_result = pipeline.index_course_document(
        source=SAMPLE_COURSE_CONTENT,
        course_id=course_id,
        filename="elementary_cs_curriculum_sections.txt",
        is_pasted=True
    )
    print(f"Indexing Status: {ingest_result['status']}")
    print(f"Document ID: {ingest_result.get('document_id')}")
    print(f"Version: {ingest_result.get('document_version')}")
    print(f"Chunks Indexed: {ingest_result.get('chunks_indexed')}")

    # 3. Test Retrieval with Three Target Queries
    print("\n--- 3. TESTING THREE DISTINCT SEARCH QUERIES ---")
    retriever = pipeline.get_retriever(course_id=course_id)

    queries = [
        ("Query 1 (Exact Technical Keywords):", "E5-PRO-VD-06: Use variables to store, compare, and modify data within a program"),
        ("Query 2 (Semantically Similar Wording):", "Systematic debugging and tracking variable values to find and fix errors in software"),
        ("Query 3 (Unrelated Domain Query):", "Photosynthesis and cellular energy production in green plant chloroplasts")
    ]

    for label, q_text in queries:
        print(f"\n>>> {label}")
        print(f"    Query Text: \"{q_text}\"")

        # Hybrid search
        hybrid_res = retriever.hybrid_search(query=q_text, top_k=2)
        print(f"    Hybrid Results Returned: {len(hybrid_res)}")
        for r_idx, r in enumerate(hybrid_res, 1):
            payload = r["payload"]
            print(f"    [Rank {r_idx}] RRF Score: {r['rrf_score']:.5f} | Dense Rank: {r['dense_rank']} (Score: {r['dense_score']:.4f}) | Sparse Rank: {r['sparse_rank']}")
            print(f"           Heading: {payload.get('section_heading')} | Page: {payload.get('page_number')}")
            snippet = payload.get('chunk_text', '').replace('\n', ' ')[:110]
            print(f"           Snippet: {snippet}...")

    # 4. Verify LangChain BaseRetriever Interface
    print("\n--- 4. VERIFYING LANGCHAIN BASERETRIEVER OUTPUT ---")
    lc_docs = retriever.invoke("wireless network transmission Wi-Fi and Bluetooth")
    print(f"LangChain Documents retrieved: {len(lc_docs)}")
    if lc_docs:
        d = lc_docs[0]
        print(f"Top Document Page Content: {d.page_content[:90]}...")
        print(f"Top Document Metadata: {d.metadata}")
        assert "section_heading" in d.metadata
        assert "page_number" in d.metadata
        assert d.metadata["rrf_score"] > 0

    pipeline.close()
    print("\n" + "=" * 80)
    print("PHASE 1 FINAL CSTA VERIFICATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    main()

