# OfferGuard — Fake Job Offer & Scam Detector

Full-stack forensic web application for detecting fraudulent job offers, impersonation emails, advance-fee traps, and risky recruiting links.

## Features

1. **Multi-Signal Heuristic & NLP Scam Analyzer**
   - Detects advance-fee/onboarding payments, equipment check scams, crypto/gift card requests, package reshipping traps, Telegram/WhatsApp-only interviews, artificial urgency, and early PII/banking harvesting.
   - Interactive **Forensic Text Inspector** highlights exact offending phrases inline.
   - Explainable **Unigram + Bigram Naive Bayes Classifier** shows scam probability alongside top scam and legitimate phrase contributions.

2. **Email, URL & Domain Verification**
   - Extracts emails, URLs, domains, phone numbers, messaging handles, and compensation mentions.
   - Flags free webmail recruiters (`gmail.com`, `outlook.com`, etc.), high-risk TLDs, and brand/typosquatting impersonation (`-careers`, `-hr`, edit-distance matches).
   - Performs live **DNS** (`A`, `MX`, `SPF`, `DMARC`) and **RDAP** domain-age & registrar lookups.

3. **Document & Screenshot Parsing**
   - Supports `.pdf`, `.docx`, `.eml`, `.txt`, and `.png`/`.jpg`/`.webp` offer letters.
   - Extracts EML headers (`From`, `Reply-To`, `Subject`) automatically and runs client-side **Tesseract.js OCR** on uploaded screenshots.

4. **Candidate Safety Checklist & Safe Reply Template**
   - Interactive verification checklist tailored to detected findings.
   - Copyable verification reply template and links to official scam reporting portals.

## Quick Start

### Backend (FastAPI)

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

### Frontend (React + TypeScript + Vite)

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173`.

## Tests

```powershell
# Backend
cd backend
.\.venv\Scripts\pytest.exe -v

# Frontend
cd frontend
npm test
npm run build
```
