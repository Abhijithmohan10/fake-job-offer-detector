from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import re
from urllib.parse import urlparse

import dns.resolver
import httpx

from .schemas import DomainVerificationResult, ExtractedEntities

EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
FULL_EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_REGEX = re.compile(r"\bhttps?://[^\s<>\"')\]]+", re.IGNORECASE)
PHONE_REGEX = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b")
HANDLE_REGEX = re.compile(r"(?:telegram|whatsapp|signal|t\.me/)[\s:/@-]*([A-Za-z0-9_+.]{3,32})", re.IGNORECASE)
COMPENSATION_REGEX = re.compile(
    r"(?:\$|USD\s?|EUR\s?|GBP\s?)\d[\d,]*(?:\.\d{1,2})?(?:\s?(?:-|to)\s?(?:\$|USD\s?)?\d[\d,]*)?(?:\s?(?:/|\s?per\s?)\s?(?:hr|hour|day|week|wk|month|mo|year|yr|annum)|(?:\s?(?:hourly|daily|weekly|monthly|annually)))?",
    re.IGNORECASE,
)

FREE_EMAIL_PROVIDERS = {
    "gmail.com",
    "googlemail.com",
    "yahoo.com",
    "yahoo.co.uk",
    "outlook.com",
    "hotmail.com",
    "live.com",
    "msn.com",
    "proton.me",
    "protonmail.com",
    "icloud.com",
    "me.com",
    "aol.com",
    "mail.com",
    "gmx.com",
    "yandex.com",
    "zohomail.com",
    "tutanota.com",
}

SUSPICIOUS_TLDS = {
    "xyz", "top", "click", "work", "bid", "icu", "buzz", "loan", "win",
    "gq", "tk", "ml", "cf", "ga", "quest", "monster", "rest", "cyou", "cfd",
}

KNOWN_BRAND_DOMAINS: dict[str, set[str]] = {
    "google": {"google.com", "about.google", "careers.google.com"},
    "amazon": {"amazon.com", "amazon.jobs"},
    "microsoft": {"microsoft.com", "careers.microsoft.com"},
    "apple": {"apple.com", "jobs.apple.com"},
    "meta": {"meta.com", "metacareers.com"},
    "netflix": {"netflix.com", "jobs.netflix.com"},
    "stripe": {"stripe.com"},
    "paypal": {"paypal.com"},
    "ibm": {"ibm.com"},
    "oracle": {"oracle.com"},
    "salesforce": {"salesforce.com"},
    "adobe": {"adobe.com"},
    "uber": {"uber.com"},
    "airbnb": {"airbnb.com"},
    "walmart": {"walmart.com"},
    "target": {"target.com"},
    "deloitte": {"deloitte.com"},
    "accenture": {"accenture.com"},
    "jpmorgan": {"jpmorgan.com", "jpmorganchase.com"},
    "goldmansachs": {"gs.com", "goldmansachs.com"},
}

IMPERSONATION_SUFFIXES = ("-careers", "-jobs", "-hr", "-hiring", "-recruit", "-recruiting", "-talent", "-portal", "-desk", "careers", "jobs")

LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})


def _normalize_homoglyphs(token: str) -> str:
    return token.lower().translate(LEET_MAP)


def _strip_recruiting_suffixes(sld: str) -> str:
    cleaned = sld.lower()
    changed = True
    while changed:
        changed = False
        for suffix in IMPERSONATION_SUFFIXES:
            if cleaned.endswith(suffix) and len(cleaned) > len(suffix) + 2:
                cleaned = cleaned[: -len(suffix)].rstrip("-")
                changed = True
    return cleaned


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        return _levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            ins = prev[j + 1] + 1
            dele = curr[j] + 1
            sub = prev[j] + (ca != cb)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[-1]


def _normalize_company_token(name: str) -> str:
    cleaned = re.sub(r"\b(inc|llc|ltd|corp|corporation|co|group|technologies|tech|limited)\b", "", name.lower())
    return re.sub(r"[^a-z0-9]", "", cleaned)


def extract_domain_from_url(url: str) -> str | None:
    candidate = url.strip()
    if not candidate:
        return None
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower().strip(".")
    if host.startswith("www."):
        host = host[4:]
    return host or None


def extract_entities(
    text: str,
    recruiter_email: str | None = None,
    job_url: str | None = None,
) -> ExtractedEntities:
    emails = sorted({m.group(0).lower() for m in FULL_EMAIL_REGEX.finditer(text)})
    if recruiter_email and "@" in recruiter_email:
        emails = sorted(set(emails) | {recruiter_email.strip().lower()})

    urls = sorted({m.group(0).rstrip(".,;:") for m in URL_REGEX.finditer(text)})
    if job_url and job_url.strip():
        urls = sorted(set(urls) | {job_url.strip()})

    domains: set[str] = set()
    for em in emails:
        domains.add(em.split("@", 1)[1].lower())
    for u in urls:
        d = extract_domain_from_url(u)
        if d:
            domains.add(d)

    phones = sorted({m.group(0).strip() for m in PHONE_REGEX.finditer(text)})
    handles = sorted({m.group(0).strip() for m in HANDLE_REGEX.finditer(text)})
    comp_mentions = sorted({m.group(0).strip() for m in COMPENSATION_REGEX.finditer(text) if any(ch.isdigit() for ch in m.group(0))})

    return ExtractedEntities(
        emails=emails,
        urls=urls,
        domains=sorted(domains),
        phones=phones,
        messaging_handles=handles,
        compensation_mentions=comp_mentions[:10],
    )


def detect_impersonation(domain: str, company_name: str | None) -> tuple[str | None, str | None]:
    dom = domain.lower().strip(".")
    if dom in FREE_EMAIL_PROVIDERS:
        return None, None

    sld = dom.rsplit(".", 1)[0] if "." in dom else dom
    parts = sld.split(".")
    registrable_sld = parts[-1]
    stripped_sld = _strip_recruiting_suffixes(registrable_sld)
    norm_sld = _normalize_homoglyphs(stripped_sld)

    for brand, official_domains in KNOWN_BRAND_DOMAINS.items():
        if dom in official_domains or any(dom.endswith(f".{od}") for od in official_domains):
            continue
        if brand in registrable_sld or brand in norm_sld:
            return brand.title(), f"Domain '{dom}' impersonates '{brand}' but is not an official {brand.title()} domain."
        if len(norm_sld) >= 4 and _levenshtein(norm_sld, brand) <= 1:
            return brand.title(), f"Domain '{dom}' looks like a typosquatting/homoglyph variant of '{brand}.com'."

    if company_name:
        comp_tok = _normalize_company_token(company_name)
        if len(comp_tok) >= 4:
            if registrable_sld != comp_tok and (
                comp_tok in norm_sld or _levenshtein(norm_sld, comp_tok) <= 1
            ):
                if registrable_sld != stripped_sld or _normalize_homoglyphs(registrable_sld) != registrable_sld:
                    return company_name.strip(), (
                        f"Domain '{dom}' mimics '{company_name}' using a recruiting-wrapper or lookalike pattern; verify via the official company website."
                    )
    return None, None


def _sync_dns_checks(domain: str) -> dict[str, bool]:
    resolver = dns.resolver.Resolver(configure=True)
    resolver.timeout = 2.0
    resolver.lifetime = 2.5

    results = {"a": False, "mx": False, "spf": False, "dmarc": False}
    try:
        resolver.resolve(domain, "A")
        results["a"] = True
    except Exception:
        pass

    try:
        mx_ans = resolver.resolve(domain, "MX")
        results["mx"] = len(mx_ans) > 0
    except Exception:
        pass

    try:
        txt_ans = resolver.resolve(domain, "TXT")
        for rdata in txt_ans:
            txt_val = "".join(part.decode("utf-8", errors="ignore") for part in rdata.strings).lower()
            if "v=spf1" in txt_val:
                results["spf"] = True
                break
    except Exception:
        pass

    try:
        dmarc_ans = resolver.resolve(f"_dmarc.{domain}", "TXT")
        for rdata in dmarc_ans:
            txt_val = "".join(part.decode("utf-8", errors="ignore") for part in rdata.strings).lower()
            if "v=dmarc1" in txt_val:
                results["dmarc"] = True
                break
    except Exception:
        pass

    return results


async def _fetch_rdap_info(domain: str) -> tuple[str | None, str | None, int | None]:
    # Extract registrable domain heuristic (last 2 labels for common TLDs)
    labels = domain.split(".")
    registrable = ".".join(labels[-2:]) if len(labels) >= 2 else domain
    url = f"https://rdap.org/domain/{registrable}"
    try:
        async with httpx.AsyncClient(timeout=3.0, follow_redirects=True) as client:
            resp = await client.get(url, headers={"Accept": "application/rdap+json, application/json"})
            if resp.status_code != 200:
                return None, None, None
            data = resp.json()
    except Exception:
        return None, None, None

    created_iso: str | None = None
    age_days: int | None = None
    for event in data.get("events", []) or []:
        if event.get("eventAction") in ("registration", "registered"):
            raw_date = event.get("eventDate")
            if isinstance(raw_date, str):
                created_iso = raw_date[:10]
                try:
                    dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
                    age_days = max((datetime.now(timezone.utc) - dt).days, 0)
                except ValueError:
                    pass
                break

    registrar: str | None = None
    for entity in data.get("entities", []) or []:
        roles = entity.get("roles", []) or []
        if "registrar" in roles:
            vcard = entity.get("vcardArray")
            if isinstance(vcard, list) and len(vcard) >= 2:
                for item in vcard[1]:
                    if isinstance(item, list) and len(item) >= 4 and item[0] == "fn":
                        registrar = str(item[3])
                        break
            if not registrar:
                registrar = entity.get("handle")
            break

    return registrar, created_iso, age_days


async def verify_domain(
    domain: str,
    source: str,
    company_name: str | None = None,
    run_live_checks: bool = True,
) -> DomainVerificationResult:
    dom = domain.lower().strip(".")
    tld = dom.rsplit(".", 1)[-1] if "." in dom else ""
    is_free = dom in FREE_EMAIL_PROVIDERS
    is_suspicious_tld = tld in SUSPICIOUS_TLDS
    imp_target, imp_reason = detect_impersonation(dom, company_name)

    notes: list[str] = []
    if is_free:
        notes.append("Uses a free consumer webmail provider rather than a verified corporate domain.")
    if is_suspicious_tld:
        notes.append(f"Uses high-risk TLD '.{tld}' frequently abused in phishing/scam campaigns.")
    if imp_reason:
        notes.append(imp_reason)

    if not run_live_checks:
        return DomainVerificationResult(
            domain=dom,
            source=source,
            is_free_email_provider=is_free,
            is_suspicious_tld=is_suspicious_tld,
            impersonation_target=imp_target,
            impersonation_reason=imp_reason,
            lookup_status="skipped",
            notes=notes,
        )

    dns_task = asyncio.to_thread(_sync_dns_checks, dom)
    rdap_task = _fetch_rdap_info(dom) if not is_free else asyncio.sleep(0, result=(None, None, None))
    dns_res, rdap_res = await asyncio.gather(dns_task, rdap_task)
    registrar, created_date, age_days = rdap_res

    if not dns_res["a"] and not dns_res["mx"]:
        notes.append("Domain has no active A or MX DNS records (may be unregistered or offline).")
        status = "offline_or_timeout"
    elif dns_res["mx"] and not dns_res["spf"] and not dns_res["dmarc"]:
        notes.append("Domain lacks both SPF and DMARC email authentication records.")
        status = "verified"
    else:
        status = "verified" if (registrar or created_date or dns_res["a"] or dns_res["mx"]) else "partial"

    if age_days is not None and age_days < 90:
        notes.append(f"Newly registered domain ({age_days} days old) — common indicator of disposable scam infrastructure.")

    return DomainVerificationResult(
        domain=dom,
        source=source,
        is_free_email_provider=is_free,
        is_suspicious_tld=is_suspicious_tld,
        impersonation_target=imp_target,
        impersonation_reason=imp_reason,
        has_mx_records=dns_res["mx"],
        has_a_records=dns_res["a"],
        has_spf=dns_res["spf"],
        has_dmarc=dns_res["dmarc"],
        registrar=registrar,
        created_date=created_date,
        domain_age_days=age_days,
        lookup_status=status,
        notes=notes,
    )


async def verify_all_domains(
    entities: ExtractedEntities,
    company_name: str | None = None,
    recruiter_email: str | None = None,
    job_url: str | None = None,
    run_live_checks: bool = True,
) -> list[DomainVerificationResult]:
    domain_sources: dict[str, str] = {}

    if recruiter_email and "@" in recruiter_email:
        d = recruiter_email.strip().lower().split("@", 1)[1]
        domain_sources[d] = "recruiter_email"

    if job_url:
        d = extract_domain_from_url(job_url)
        if d and d not in domain_sources:
            domain_sources[d] = "job_url"

    for em in entities.emails:
        d = em.split("@", 1)[1].lower()
        if d not in domain_sources:
            domain_sources[d] = "text_email"

    for u in entities.urls:
        d = extract_domain_from_url(u)
        if d and d not in domain_sources:
            domain_sources[d] = "text_url"

    # Cap to 6 unique domains to keep latency snappy
    targets = list(domain_sources.items())[:6]
    if not targets:
        return []

    tasks = [
        verify_domain(dom, src, company_name=company_name, run_live_checks=run_live_checks)
        for dom, src in targets
    ]
    return await asyncio.gather(*tasks)
