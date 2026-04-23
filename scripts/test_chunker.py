"""Quick test for the chunker with a realistic medical document."""

from app.core.config import get_settings
from app.ingestion.chunker import MedicalChunker
from app.ingestion.validators import validate_chunks, count_tokens
from app.schemas.ingest import ParsedDocument, ParsedPage

MEDICAL_TEXT = """# PATIENT DISCHARGE SUMMARY

## Demographics
Patient Name: Ahmed Khan, Age: 55 years, Gender: Male
MRN: 12345678, Date of Admission: 10-Apr-2026
Date of Discharge: 14-Apr-2026

## Chief Complaint
The patient presented to the emergency department with complaints of chest pain radiating to the left arm, associated with sweating and shortness of breath for the past 3 hours. The pain was described as crushing in nature and scored 8 out of 10 on the pain scale. Patient has a history of hypertension and Type 2 Diabetes Mellitus for the past 10 years.

## Laboratory Results

| Test | Result | Reference Range | Status |
|------|--------|----------------|--------|
| Troponin I | 2.5 ng/mL | < 0.04 ng/mL | CRITICAL |
| CK-MB | 45 U/L | 0-25 U/L | HIGH |
| HbA1c | 9.2% | < 7% | HIGH |
| FBS | 245 mg/dL | 70-100 mg/dL | HIGH |
| Total Cholesterol | 265 mg/dL | < 200 mg/dL | HIGH |
| LDL | 165 mg/dL | < 100 mg/dL | HIGH |
| Creatinine | 1.1 mg/dL | 0.7-1.3 mg/dL | NORMAL |

## Diagnosis
1. Acute ST-Elevation Myocardial Infarction (STEMI) - anterior wall
2. Type 2 Diabetes Mellitus - poorly controlled
3. Dyslipidemia
4. Essential Hypertension - Stage 2

## Treatment Given
The patient underwent primary percutaneous coronary intervention (PCI) with stent placement in the left anterior descending artery. Dual antiplatelet therapy was initiated with Aspirin 150mg and Clopidogrel 75mg. The patient was started on Atorvastatin 80mg for aggressive lipid management. Insulin therapy was optimized with Insulin Glargine 20 units at bedtime and Insulin Aspart sliding scale for meals. Metformin was continued at 1000mg twice daily. Blood pressure was managed with Ramipril 5mg and Amlodipine 5mg daily.

## Follow-up Plan
1. Cardiology follow-up in 1 week for post-PCI assessment
2. Endocrinology referral for diabetes management optimization
3. Cardiac rehabilitation program enrollment
4. Repeat echocardiogram in 4 weeks
5. Lipid panel and HbA1c recheck in 3 months
"""


def main():
    settings = get_settings()
    chunker = MedicalChunker(settings)

    doc = ParsedDocument(
        source_file="patient_ahmed_discharge.pdf",
        total_pages=2,
        pages=[
            ParsedPage(page_number=1, text=MEDICAL_TEXT[: len(MEDICAL_TEXT) // 2]),
            ParsedPage(page_number=2, text=MEDICAL_TEXT[len(MEDICAL_TEXT) // 2 :]),
        ],
        full_text=MEDICAL_TEXT,
        all_tables=[],
    )

    chunks = chunker.chunk(doc)

    print(f"\nTotal chunks: {len(chunks)}\n")
    for i, c in enumerate(chunks):
        tokens = count_tokens(c.content)
        section = c.metadata.section_title or "(no section)"
        ctype = c.metadata.chunk_type.value.upper()
        preview = c.content[:120].replace("\n", " ")
        print(f"  Chunk {i}: [{ctype}] {tokens} tokens | section: {section}")
        print(f"    {preview}...")
        print()

    # GATE 2
    failures = validate_chunks(chunks, doc.source_file, min_tokens=30, max_tokens=600)
    if failures:
        print(f"GATE 2 FAILURES: {failures}")
    else:
        print("[PASS] GATE 2: All chunks valid")

    # Verify table is intact
    table_chunks = [c for c in chunks if c.metadata.chunk_type.value == "table"]
    if table_chunks:
        print(f"[PASS] Table preserved as single chunk ({count_tokens(table_chunks[0].content)} tokens)")
        print(f"  Table has {table_chunks[0].content.count(chr(10)) + 1} rows")
    else:
        print("[INFO] No table chunks detected (tables may be inline)")


if __name__ == "__main__":
    main()
