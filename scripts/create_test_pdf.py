"""Create a sample medical PDF for testing the ingestion pipeline."""

import fitz  # PyMuPDF

doc = fitz.open()

# Page 1: Patient info + Chief Complaint
page1 = doc.new_page()
page1.insert_text(
    (72, 72),
    "PATIENT DISCHARGE SUMMARY\n"
    "================================\n\n"
    "Patient Name: Ahmed Khan\n"
    "Age: 55 years | Gender: Male\n"
    "MRN: 12345678\n"
    "Date of Admission: 10-Apr-2026\n"
    "Date of Discharge: 14-Apr-2026\n"
    "Attending Physician: Dr. Sarah Ahmed\n\n"
    "CHIEF COMPLAINT\n"
    "----------------\n"
    "The patient presented to the emergency department with complaints\n"
    "of chest pain radiating to the left arm, associated with sweating\n"
    "and shortness of breath for the past 3 hours. The pain was described\n"
    "as crushing in nature and scored 8 out of 10 on the pain scale.\n"
    "Patient has a history of hypertension and Type 2 Diabetes Mellitus\n"
    "for the past 10 years. He is a known smoker with 20 pack-year history.\n\n"
    "HISTORY OF PRESENT ILLNESS\n"
    "--------------------------\n"
    "The patient was in his usual state of health until 3 hours prior to\n"
    "presentation when he developed sudden onset severe retrosternal chest\n"
    "pain while climbing stairs. The pain was associated with diaphoresis\n"
    "and dyspnea. He took sublingual nitroglycerin without relief.\n",
    fontsize=10,
)

# Page 2: Lab results + Diagnosis + Treatment
page2 = doc.new_page()
page2.insert_text(
    (72, 72),
    "LABORATORY RESULTS\n"
    "-------------------\n\n"
    "Test              Result     Reference Range    Status\n"
    "Troponin I        2.5 ng/mL  < 0.04 ng/mL      CRITICAL\n"
    "CK-MB             45 U/L     0-25 U/L           HIGH\n"
    "HbA1c             9.2%       < 7%               HIGH\n"
    "Fasting BS        245 mg/dL  70-100 mg/dL       HIGH\n"
    "Total Cholesterol 265 mg/dL  < 200 mg/dL        HIGH\n"
    "LDL Cholesterol   165 mg/dL  < 100 mg/dL        HIGH\n"
    "HDL Cholesterol   35 mg/dL   > 40 mg/dL         LOW\n"
    "Creatinine        1.1 mg/dL  0.7-1.3 mg/dL      NORMAL\n"
    "Hemoglobin        11.2 g/dL  13-17 g/dL         LOW\n\n"
    "DIAGNOSIS\n"
    "---------\n"
    "1. Acute ST-Elevation Myocardial Infarction (STEMI) - anterior wall\n"
    "2. Type 2 Diabetes Mellitus - poorly controlled (HbA1c 9.2%)\n"
    "3. Dyslipidemia\n"
    "4. Essential Hypertension - Stage 2\n"
    "5. Anemia - mild (Hb 11.2)\n\n"
    "TREATMENT\n"
    "---------\n"
    "The patient underwent primary percutaneous coronary intervention\n"
    "(PCI) with drug-eluting stent placement in the left anterior\n"
    "descending (LAD) artery. The procedure was successful with TIMI-3\n"
    "flow achieved. Dual antiplatelet therapy was initiated with Aspirin\n"
    "150mg and Clopidogrel 75mg daily. Atorvastatin 80mg was started.\n"
    "Insulin Glargine 20 units at bedtime. Metformin 1000mg BD continued.\n"
    "Ramipril 5mg and Amlodipine 5mg for blood pressure control.\n\n"
    "FOLLOW-UP PLAN\n"
    "--------------\n"
    "1. Cardiology follow-up in 1 week\n"
    "2. Endocrinology referral for diabetes optimization\n"
    "3. Cardiac rehabilitation program\n"
    "4. Repeat echo in 4 weeks\n"
    "5. Lipid panel and HbA1c recheck in 3 months\n",
    fontsize=10,
)

output_path = "test_pdfs/patient_ahmed_discharge.pdf"
doc.save(output_path)
doc.close()
print(f"Created test PDF: {output_path}")
