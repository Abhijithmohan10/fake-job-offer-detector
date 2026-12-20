from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from .schemas import NlpAssessment, NlpTokenContribution

TOKEN_PATTERN = re.compile(r"[a-z0-9]{2,}")

# Curated training corpus covering major job scam archetypes vs legitimate offers.
SCAM_SAMPLES: list[str] = [
    "Congratulations! You have been selected for a remote data entry clerk position paying $45 per hour. No experience needed. Send your full name, address, and bank account details to receive a check to purchase your home office equipment from our authorized vendor.",
    "Immediate hiring! Earn $500 daily working 2 hours from home liking YouTube videos and reviewing products. Message our hiring manager on Telegram @hr_recruiter_global or WhatsApp to claim your spot today. Deposit $50 USDT to unlock VIP tasks.",
    "Urgent offer letter from Google Careers. Interview was conducted via text chat on Signal. Please pay a refundable $150 background check and onboarding fee via Zelle or gift card within 24 hours or your offer will be revoked.",
    "We found your resume on Indeed and are pleased to offer you a remote executive assistant role at $3,800 weekly. No interview required. Reply with your SSN, driver license photo, and banking routing number for direct deposit setup.",
    "Amazon HR Department: Your application is approved! We will email you a cashier check to buy your MacBook Pro and printer from our certified supplier. Deposit the check via mobile app and wire the remaining balance immediately.",
    "Work from home package forwarding specialist! Receive parcels at your home address, inspect labels, and reship them using prepaid labels. Earn $4,200/month plus $50 bonus per package. Must start today.",
    "Hello dear applicant, congrats on passing the online questionnaire. Your salary is $85/hr for remote customer support. Contact recruiter on WhatsApp +1-555-0199 right away and pay $99 for training software license.",
    "Crypto arbitrage & task optimization job! Complete 40 daily app orders to earn 30% commission. Recharge your merchant wallet with cryptocurrency to clear negative balance and withdraw your earnings.",
    "Confidential recruitment: Microsoft Talent Team via microsoft-careers-hr@gmail.com. You are pre-approved for Senior Analyst ($160,000/yr). Send passport scan and $200 visa processing fee via Western Union immediately.",
    "Make $3000 a week part-time typing documents at home! Zero skills required. Kindly purchase Apple gift cards to verify your identity for payroll activation.",
    "Dear candidate, due to urgent project deadline your interview is waived. Sign the attached offer and send $120 refundable security deposit for your company laptop shipment.",
    "Greetings! I am HR Director at Apple Inc (apple.recruitment.desk@outlook.com). Download Telegram and message @apple_hr_desk for a 15-minute text interview and immediate hiring.",
    "Mystery shopper assignment! Cash the enclosed $2,400 check, keep $400 as your pay, and transfer $2,000 via MoneyGram to evaluate transfer speed. Reply urgently!",
    "Remote payroll clerk needed urgently. $60/hour flexible hours. Send your credit score report and bank login credentials so our finance team can verify your direct deposit eligibility.",
    "Exciting job opportunity! Earn $70/hr clicking ads and rating hotel bookings. No resume needed. Top up $100 in Bitcoin to activate your work dashboard.",
    "Final notice: Your job slot expires in 3 hours. Confirm acceptance by paying the $75 administrative registration fee via CashApp.",
    "Virtual assistant role paying $1,500/week. Employer is traveling abroad and will send a check for charity supplies and your first week salary. Deduct your pay and wire the rest.",
    "Join our global affiliate team! Guaranteed $10,000 monthly passive income. Pay $49 starter kit fee today to receive your official company ID badge.",
]

LEGITIMATE_SAMPLES: list[str] = [
    "We are pleased to offer you the position of Software Engineer II at Acme Corp. Your annual base salary will be $135,000 paid bi-weekly, subject to standard tax withholdings. This offer is contingent upon completion of a standard background check conducted through our third-party partner Checkr after you sign via DocuSign.",
    "Thank you for interviewing with our engineering team on Zoom over the past three weeks. Following your technical loop and hiring manager review, we would like to extend a formal offer for the Backend Developer role in Austin, TX (hybrid 3 days/week).",
    "Role: Senior Product Designer. Responsibilities include leading design systems, collaborating with product managers and frontend engineers, conducting user research, and shipping accessible web interfaces. Benefits include medical, dental, vision, 401(k) match, and 20 days PTO.",
    "Hi Alex, thanks for applying via our careers portal at careers.stripe.com. I am a technical recruiter at Stripe and would love to schedule a 30-minute introductory phone screen using our Calendly link. Please let me know your availability this week.",
    "Qualifications: Bachelor's degree in Computer Science or equivalent experience, 3+ years working with Python, FastAPI, PostgreSQL, and React. Competitive compensation range $115,000 - $145,000 depending on experience and location.",
    "Welcome to our Summer Data Science Internship program! After completing the coding assessment and panel interview, your start date is June 2. Please upload your I-9 work authorization documents securely inside Workday during your first week.",
    "Registered Nurse (RN) - Full Time Day Shift. Requirements: Active state RN license, BLS certification, 2+ years acute care experience. Hourly rate $42-$52/hr based on clinical ladder, shift differentials, and tuition reimbursement.",
    "We never charge candidates any fees at any stage of our recruiting process, and all official communications come from @company.com email addresses. Apply directly on our official Greenhouse job board.",
    "Offer of Employment: Marketing Manager. Base compensation $92,000/year, eligible for 10% annual performance bonus. Equipment including a company laptop will be shipped directly by our IT department at no cost to you.",
    "Your panel interview with our Director of Operations and Lead DevOps Engineer is confirmed for Thursday at 2:00 PM EST via Microsoft Teams. Attached is the interview agenda and team bios.",
    "Account Executive - Mid-Market SaaS. Base salary $80,000 plus $80,000 OTE uncapped commission. Requires 2+ years B2B SaaS closing experience, Salesforce proficiency, and strong territory planning.",
    "Human Resources Coordinator (On-site, Chicago). Support onboarding, employee relations, HRIS administration, and benefits enrollment. $62,000 - $68,000 annually plus commuter benefits.",
    "Thank you for submitting your application for Staff Security Engineer. Our recruiting team reviews applications in order of receipt and will reach out via our official domain if your background aligns with the role.",
    "Financial Analyst position: Analyze quarterly variance, build financial models in Excel, prepare board reporting decks, and partner with department leads. CPA or CFA progress preferred.",
    "Customer Success Specialist - Remote (US). Manage a portfolio of SMB accounts, lead onboarding calls, track renewal health, and partner with product support. $65,000 base + quarterly bonus.",
]

STOPWORDS = {
    "the", "and", "for", "are", "with", "you", "your", "our", "this", "that",
    "from", "will", "have", "has", "been", "being", "was", "were", "can",
    "all", "any", "not", "but", "into", "about", "more", "than", "also",
    "per", "who", "what", "when", "where", "how", "why", "its", "their",
}


def _tokenize(text: str) -> list[str]:
    words = [w for w in TOKEN_PATTERN.findall(text.lower()) if w not in STOPWORDS]
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


class ScamNaiveBayesClassifier:
    """Explainable unigram+bigram Multinomial Naive Bayes classifier."""

    def __init__(self) -> None:
        self.scam_counts: Counter[str] = Counter()
        self.legit_counts: Counter[str] = Counter()
        self.scam_total = 0
        self.legit_total = 0
        self.vocab: set[str] = set()
        self.log_prior_scam = math.log(0.5)
        self.log_prior_legit = math.log(0.5)
        self._fit(SCAM_SAMPLES, LEGITIMATE_SAMPLES)

    def _fit(self, scam_docs: list[str], legit_docs: list[str]) -> None:
        for doc in scam_docs:
            tokens = _tokenize(doc)
            self.scam_counts.update(tokens)
            self.scam_total += len(tokens)
            self.vocab.update(tokens)

        for doc in legit_docs:
            tokens = _tokenize(doc)
            self.legit_counts.update(tokens)
            self.legit_total += len(tokens)
            self.vocab.update(tokens)

        total_docs = len(scam_docs) + len(legit_docs)
        self.log_prior_scam = math.log(len(scam_docs) / total_docs)
        self.log_prior_legit = math.log(len(legit_docs) / total_docs)

    def _token_log_likelihoods(self, token: str) -> tuple[float, float]:
        vocab_size = max(len(self.vocab), 1)
        alpha = 1.0
        p_scam = (self.scam_counts[token] + alpha) / (self.scam_total + alpha * vocab_size)
        p_legit = (self.legit_counts[token] + alpha) / (self.legit_total + alpha * vocab_size)
        return math.log(p_scam), math.log(p_legit)

    def predict(self, text: str) -> NlpAssessment:
        tokens = _tokenize(text)
        if not tokens:
            return NlpAssessment(
                scam_probability=0.5,
                predicted_label="legitimate",
                confidence=0.0,
                top_scam_signals=[],
                top_legit_signals=[],
            )

        log_scam = self.log_prior_scam
        log_legit = self.log_prior_legit
        token_deltas: dict[str, float] = {}

        # Deduplicate repeated spammy tokens partially via sublinear tf scaling
        counts = Counter(tokens)
        for token, count in counts.items():
            if token not in self.vocab:
                continue
            tf_weight = 1.0 + math.log(count)
            ll_scam, ll_legit = self._token_log_likelihoods(token)
            log_scam += tf_weight * ll_scam
            log_legit += tf_weight * ll_legit
            token_deltas[token] = tf_weight * (ll_scam - ll_legit)

        # Softmax with temperature damping so short texts aren't overconfident
        diff = max(min((log_scam - log_legit) * 0.45, 20.0), -20.0)
        scam_prob = 1.0 / (1.0 + math.exp(-diff))
        scam_prob = round(scam_prob, 4)

        predicted = "scam" if scam_prob >= 0.5 else "legitimate"
        confidence = round(abs(scam_prob - 0.5) * 2.0, 4)

        scam_contribs = sorted(
            ((tok, w) for tok, w in token_deltas.items() if w > 0.15),
            key=lambda item: item[1],
            reverse=True,
        )[:6]
        legit_contribs = sorted(
            ((tok, abs(w)) for tok, w in token_deltas.items() if w < -0.15),
            key=lambda item: item[1],
            reverse=True,
        )[:6]

        return NlpAssessment(
            scam_probability=scam_prob,
            predicted_label=predicted,
            confidence=confidence,
            top_scam_signals=[
                NlpTokenContribution(
                    token=tok.replace("_", " "),
                    weight=round(w, 3),
                    direction="scam",
                )
                for tok, w in scam_contribs
            ],
            top_legit_signals=[
                NlpTokenContribution(
                    token=tok.replace("_", " "),
                    weight=round(w, 3),
                    direction="legitimate",
                )
                for tok, w in legit_contribs
            ],
        )


@lru_cache(maxsize=1)
def get_classifier() -> ScamNaiveBayesClassifier:
    return ScamNaiveBayesClassifier()
