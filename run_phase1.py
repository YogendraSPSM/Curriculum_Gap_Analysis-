"""Phase 1 demonstration script for Atlas Project 8.

Demonstrates:
1. Ingesting course content (pasted text / PDF)
2. Safe versioned indexing into local Qdrant
3. Duplicate hash detection
4. Standards parsing with optional standard IDs
5. Hybrid retrieval using Dense + Sparse + Reciprocal Rank Fusion
6. LangChain BaseRetriever output verification
"""

import sys
from rag.document_utils import extract_document_content
from rag.rag_pipeline import AtlasRAGPipeline
from rag.standards_parser import parse_standards_file


SAMPLE_COURSE_TEXT = """
# Unit 1: Introduction to Python Programming

## 1.1 Variables, Expressions, and Basic Types
In Python, variables are used to store data in computer memory. You assign values to variables using the assignment operator (=).
Python supports several primary data types including integers (int), floating-point numbers (float), strings (str), and booleans (bool).
Variables in Python are dynamically typed, meaning you do not have to declare the type explicitly before assigning a value.

Example:
age = 15
student_name = "Alex"
is_enrolled = True
gpa = 3.85

## 1.2 Control Flow: Conditionals and Branching
Programs make decisions based on logical conditions using if, elif, and else statements.
Python relies on indentation (whitespace at the beginning of a line) to define scope in the code.
Comparison operators include equal (==), not equal (!=), greater than (>), and less than (<). Logical operators include and, or, and not.

Example:
if age >= 18:
    print("Eligible to vote")
elif age >= 16:
    print("Eligible for driving permit")
else:
    print("Underage")

# Unit 2: Iteration and Modular Code

## 2.1 Loops and Iteration
Python provides two main loop structures: while loops and for loops.
A while loop repeats as long as a condition remains true. A for loop iterates over a sequence, such as a list or a range of numbers.
You can use break to exit a loop early, and continue to skip to the next iteration.

Example:
for i in range(5):
    print("Iteration count:", i)

## 2.2 Defining and Using Functions
Functions are reusable blocks of code that perform a specific task.
You define a function using the def keyword, followed by the function name and parentheses containing parameters.
Functions can take arguments, perform calculations, and return results using the return statement.
Organizing code into functions improves readability, promotes reusability, and reduces bugs.
"""


SAMPLE_STANDARDS_TEXT = """
Standard ID: 1B-AP-10
Concept: Algorithms & Programming
Subconcept: Variables
Title: Create programs that use variables to store and modify data
Description: Create programs that store data in variables, modify values through calculations or inputs, and retrieve the stored data to control program output.
Boundary Statement: Assessment is limited to basic data types (integers, strings, and booleans) in a text-based or block-based environment.

Standard ID: 2-AP-12
Concept: Algorithms & Programming
Subconcept: Control
Title: Design and iteratively develop programs that combine control structures
Description: Design and iteratively develop computational artifacts that combine control structures, including nested loops and compound conditionals.
Boundary Statement: Focus on clear flow of control and testing condition edge cases.

Concept: Algorithms & Programming
Subconcept: Modularity
Title: Decompose problems into smaller components using functions
Description: Break down complex computational problems into reusable functions that take inputs, execute modular operations, and return values.
Clarification: Students should identify repeated patterns and encapsulate them in defined procedures.
"""


def main():
    print("=" * 70)
    print("ATLAS PROJECT 8 — PHASE 1: RAG PIPELINE DEMONSTRATION")
    print("=" * 70)

    course_id = "cs_intro_python"
    pipeline = AtlasRAGPipeline()

    try:
        # Step 1: Ingest Course Document
        print("\n[Step 1] Ingesting and Indexing Course Content...")
        ingest_result = pipeline.index_course_document(
            source=SAMPLE_COURSE_TEXT,
            course_id=course_id,
            filename="intro_python_units_1_2.txt",
            is_pasted=True
        )
        print(f"Status: {ingest_result['status']}")
        print(f"Document ID: {ingest_result.get('document_id')}")
        print(f"Version: {ingest_result.get('document_version')}")
        print(f"Chunks Indexed: {ingest_result.get('chunks_indexed')}")

        # Step 2: Demonstrate Duplicate Prevention
        print("\n[Step 2] Testing Duplicate Upload Prevention...")
        dup_result = pipeline.index_course_document(
            source=SAMPLE_COURSE_TEXT,
            course_id=course_id,
            filename="intro_python_units_1_2.txt",
            is_pasted=True
        )
        print(f"Duplicate upload status: {dup_result['status']} (Reason: {dup_result.get('reason')})")

        # Step 3: Parse Target Standards
        print("\n[Step 3] Parsing Standards Framework...")
        standards_result = pipeline.parse_standards(
            source=SAMPLE_STANDARDS_TEXT,
            filename="cs_standards_sample.txt",
            is_pasted=True
        )
        print(f"Total Standards Parsed: {standards_result.total_parsed}")
        for idx, std in enumerate(standards_result.standards, start=1):
            std_code = std.standard_id or f"[No Official ID: {std.record_id}]"
            print(f"  {idx}. {std_code} | {std.title or 'No Title'}")
            print(f"     Description: {std.description[:85]}...")

        # Step 4: Hybrid Retrieval for Target Standard
        target_standard = standards_result.standards[0]  # 1B-AP-10 (Variables)
        print(f"\n[Step 4] Hybrid Retrieval (Dense + Sparse RRF) for: {target_standard.standard_id}...")
        results = pipeline.retrieve_for_standard(
            standard=target_standard,
            course_id=course_id,
            top_k=3
        )

        print(f"Retrieved {len(results)} evidence chunks:")
        for rank, r in enumerate(results, start=1):
            payload = r["payload"]
            print(f"\n  [Rank {rank}] RRF Score: {r['rrf_score']:.5f}")
            print(f"  Dense Rank: {r['dense_rank']} (Score: {r['dense_score']:.4f}) | Sparse Rank: {r['sparse_rank']}")
            print(f"  Section: {payload.get('section_heading')} | Page: {payload.get('page_number')}")
            snippet = payload.get('chunk_text', '').replace('\n', ' ')
            print(f"  Snippet: {snippet[:150]}...")

        # Step 5: Test Standard Without Official ID
        standard_no_id = standards_result.standards[2]  # Modularity
        print(f"\n[Step 5] Hybrid Retrieval for Unnumbered Standard ({standard_no_id.record_id})...")
        unnum_results = pipeline.retrieve_for_standard(
            standard=standard_no_id,
            course_id=course_id,
            top_k=2
        )
        for rank, r in enumerate(unnum_results, start=1):
            payload = r["payload"]
            print(f"  [Rank {rank}] RRF Score: {r['rrf_score']:.5f} | Section: {payload.get('section_heading')}")

        # Step 6: Verify LangChain BaseRetriever Compatibility
        print("\n[Step 6] Testing LangChain BaseRetriever Interface...")
        langchain_retriever = pipeline.get_retriever(course_id=course_id)
        docs = langchain_retriever.invoke("functions and reusable code")
        print(f"Retrieved {len(docs)} LangChain Document objects.")
        if docs:
            first_doc = docs[0]
            print(f"  First Doc Metadata keys: {list(first_doc.metadata.keys())}")
            print(f"  Section: {first_doc.metadata.get('section_heading')}")
            print(f"  RRF Score: {first_doc.metadata.get('rrf_score')}")

        print("\n" + "=" * 70)
        print("ALL PHASE 1 DEMONSTRATION STEPS COMPLETED SUCCESSFULLY!")
        print("Zero external LLM API calls executed.")
        print("=" * 70)

    finally:
        pipeline.close()


if __name__ == "__main__":
    main()

