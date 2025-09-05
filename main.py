# main.py
import argparse
import asyncio
import logging
from datetime import datetime
from typing import Literal, Optional
import os
import time
import json
import math
import re
from statistics import pstdev

import requests  # OAuth + appels HTTP directs AskNews

from dotenv import load_dotenv
load_dotenv(override=True)

# --- LiteLLM base ---
os.environ["LITELLM_USE_RESPONSES_API"] = "false"
os.environ["LITELLM_LOG"] = os.getenv("LITELLM_LOG", "INFO")

# --- OpenRouter bridge ---
if os.environ.get("OPENROUTER_API_KEY"):
    os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
    os.environ["OPENAI_API_BASE"] = "https://openrouter.ai/api/v1"

os.environ["MODEL_NAME"] = os.environ.get("MODEL_PRIMARY", "openrouter/openai/gpt-4o-mini")

# ---- Calibration toggles ----
CALIBRATION_ON = os.getenv("CALIBRATION_ON", "true").lower() == "true"
CAL_ALPHA = float(os.getenv("CAL_ALPHA", "0.25"))      # shrink binaire vers prior
CAL_BETA  = float(os.getenv("CAL_BETA", "0.15"))       # mix quasi-uniforme MCQ
NUM_WIDEN = float(os.getenv("NUMERIC_WIDEN", "0.15"))  # élargissement P10–P90 si faible évidence
PRIOR_BIN = float(os.getenv("PRIOR_BIN", "0.5"))

ASKNEWS_PER_PAGE = max(1, min(int(os.getenv("ASKNEWS_PER_PAGE", "10")), 10))
ASKNEWS_MAX_PAGES = max(0, min(int(os.getenv("ASKNEWS_MAX_PAGES", "1")), 5))
_BAD_DOMAINS = {
    d.strip().lower()
    for d in os.getenv(
        "ASKNEWS_BAD_DOMAINS",
        "schwartzreport.net,medium.com,indiandefencereview.com"
    ).split(",")
    if d.strip()
}

from forecasting_tools import (
    AskNewsSearcher,  # gardé si utilisé ailleurs
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusApi,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    BinaryPrediction,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)

logger = logging.getLogger(__name__)

# ----------------------------- AskNews / EXA helpers -----------------------------
def _asknews_available() -> bool:
    return bool(
        os.getenv("ASKNEWS_API_KEY")
        or (
            os.getenv("ASKNEWS_CLIENT_ID")
            and (os.getenv("ASKNEWS_SECRET") or os.getenv("ASKNEWS_CLIENT_SECRET"))
        )
    )

def _normalize_asknews_env() -> None:
    sec = os.getenv("ASKNEWS_SECRET")
    if sec and not os.getenv("ASKNEWS_CLIENT_SECRET"):
        os.environ["ASKNEWS_CLIENT_SECRET"] = sec

def _req_with_backoff(method: str, url: str, *, headers=None, params=None, json=None, data=None,
                      timeout: int = 30, max_retries: int = 3, auth=None) -> requests.Response:
    """Exponential backoff pour 429/5xx (AskNews sensible aux 429)."""
    last_exc = None
    for attempt in range(max_retries):
        try:
            r = requests.request(
                method, url,
                headers=headers, params=params, json=json, data=data,
                timeout=timeout, auth=auth
            )
            # Si 429 on retry, si 5xx on retry aussi
            if r.status_code in (429,) or 500 <= r.status_code < 600:
                sleep_s = 1.5 ** attempt
                logging.warning("AskNews %s got %s; retrying in %.1fs...", url, r.status_code, sleep_s)
                time.sleep(sleep_s)
                continue
            return r
        except Exception as e:
            last_exc = e
            sleep_s = 1.5 ** attempt
            logging.warning("AskNews request error (%s); retrying in %.1fs...", e, sleep_s)
            time.sleep(sleep_s)
    if last_exc:
        raise last_exc
    return r  # type: ignore

def _get_asknews_token() -> Optional[str]:
    cid = os.getenv("ASKNEWS_CLIENT_ID")
    sec = os.getenv("ASKNEWS_SECRET") or os.getenv("ASKNEWS_CLIENT_SECRET")
    if not (cid and sec):
        return None
    try:
        r = _req_with_backoff(
            "POST",
            "https://auth.asknews.app/oauth2/token",
            data={"grant_type": "client_credentials", "scope": "news"},
            timeout=30,
            max_retries=3,
            headers={"Accept": "application/json"},
            auth=(cid, sec),  # <-- Basic Auth requis par AskNews
        )
        if r.status_code >= 400:
            logging.warning("AskNews OAuth failed %s %s | body=%s",
                            r.status_code, r.reason, r.text[:300])
        r.raise_for_status()
        tok = r.json().get("access_token")
        if tok:
            logging.info("AskNews OAuth token acquired.")
        return tok
    except Exception as e:
        logging.warning("Manual AskNews OAuth failed: %s", e)
        return None

def _asknews_http_search(
    query: str, token: str, n_articles: int = 10,
    method: str = "kw", historical: bool = False,
    hours_back: Optional[int] = 24, return_type: str = "both",
    offset: int = 0
) -> dict:
    """
    GET /v1/news/search (OAuth Bearer). n_articles ≤ 10 (limite plan).
    """
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    params = {
        "query": query,
        "n_articles": min(n_articles, 10),
        "method": method,                   # 'kw' | 'nl' | 'both'
        "historical": historical,           # bool
        "return_type": return_type,         # 'string' | 'dicts' | 'both'
        "offset": offset,                   # pagination
    }
    if hours_back is not None:
        params["hours_back"] = hours_back

    try:
        r = _req_with_backoff(
            "GET",
            "https://api.asknews.app/v1/news/search",
            headers=headers, params=params, timeout=30, max_retries=3
        )
        if r.status_code >= 400:
            logging.warning(
                "AskNews GET /v1/news/search failed: %s %s | params=%s | body=%s",
                r.status_code, r.reason, params, r.text[:300]
            )
        r.raise_for_status()
        data = r.json()
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logging.warning("AskNews GET error: %s", e)
        return {}

def _asknews_http_search_paged(
    query: str, token: str, per_page: int = 10, pages: int = 1,
    method: str = "kw", historical: bool = False,
    hours_back: Optional[int] = 24, return_type: str = "dicts"
) -> list[dict]:
    """
    Pagination douce : récupère per_page * pages items (cap 10/requête).
    """
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    all_items: list[dict] = []
    pages = min(pages, ASKNEWS_MAX_PAGES)
    per_page = min(per_page, ASKNEWS_PER_PAGE)
    for p in range(pages):
        params = {
            "query": query,
            "n_articles": per_page,
            "method": method,              # 'kw' pour autoriser offset
            "historical": historical,
            "return_type": return_type,    # 'dicts' pour fusionner
            "offset": p * per_page,
        }
        if hours_back is not None:
            params["hours_back"] = hours_back
        try:
            r = _req_with_backoff(
                "GET",
                "https://api.asknews.app/v1/news/search",
                headers=headers, params=params, timeout=30, max_retries=3
            )
        except Exception as e:
            logging.warning("AskNews GET page %s exception: %s", p, e)
            break

        if r.status_code >= 400:
            logging.warning(
                "AskNews GET page %s failed: %s %s | body=%s",
                p, r.status_code, r.reason, r.text[:300]
            )
            break
        data = r.json()
        items = data.get("as_dicts") or []
        if not items:
            break
        all_items.extend(items)
        if len(items) < per_page:
            break
    return all_items

def _format_asknews_payload(payload: dict) -> str:
    as_string = payload.get("as_string")
    if isinstance(as_string, str) and as_string.strip():
        return as_string
    items = payload.get("as_dicts") or []
    lines = []
    for i, it in enumerate(items[:12], 1):
        title = (it.get("title") or it.get("eng_title") or it.get("headline") or "").strip()
        url   = (it.get("article_url") or it.get("url") or it.get("link") or "").strip()
        pub   = (it.get("pub_date") or it.get("publishedAt") or it.get("date") or "").strip()
        if url:
            lines.append(f"<doc>[{i}]\nTitle: {title}\nPublished: {pub}\nSource: {url}\n</doc>")
    return "\n\n".join(lines)

def _filter_docs_block(txt: str) -> str:
    """Filtre bas-niveau pour écarter des domaines trop sensationnalistes si besoin."""
    if not txt:
        return txt
    keep = []
    block = []
    def flush_block():
        if not block:
            return
        joined = "\n".join(block)
        # détecter la ligne "Source: ..."
        m = re.search(r"Source:\s*(\S+)", joined)
        if m:
            try:
                host = m.group(1).split("/")[2].lower()
            except Exception:
                host = ""
            if any(bad in host for bad in _BAD_DOMAINS):
                block.clear()
                return
        keep.append(joined)
        block.clear()

    for line in txt.splitlines():
        if line.strip() == "" and block:
            flush_block()
        else:
            block.append(line)
    flush_block()
    return "\n\n".join(keep) if keep else txt

def _asknews_deepnews(
    query: str, token: str, search_depth: int = 2, max_depth: int = 4,
    sources: list[str] = ["asknews", "google"]
) -> str:
    """
    POST /v1/chat/deepnews (OAuth Bearer). Renvoie synthèse + liens (si autorisé par le plan).
    """
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    payload = {
        "model": "deepseek",
        "messages": [{"role": "user", "content": query}],
        "search_depth": search_depth,
        "max_depth": max_depth,
        "sources": sources,
        "return_sources": True,
        "include_entities": True,
        "inline_citations": "markdown_link",
        "append_references": True,
        "journalist_mode": True,
        "filter_params": {"return_type": "both"},
    }
    try:
        r = _req_with_backoff(
            "POST",
            "https://api.asknews.app/v1/chat/deepnews",
            headers=headers, json=payload, timeout=45, max_retries=3
        )
        if r.status_code >= 400:
            logging.warning(
                "AskNews POST /v1/chat/deepnews failed: %s %s | body=%s",
                r.status_code, r.reason, r.text[:300]
            )
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        logging.warning("AskNews deepnews error: %s", e)
        return ""

    txt = []
    if isinstance(data, dict):
        s = data.get("as_string") or data.get("content") or data.get("message") or ""
        if isinstance(s, str) and s.strip():
            txt.append(s.strip())
        refs = data.get("sources") or data.get("references") or data.get("articles") or []
        lines = []
        for i, it in enumerate(refs[:12], 1):
            title = (it.get("title") or it.get("eng_title") or "").strip()
            url   = (it.get("article_url") or it.get("url") or "").strip()
            pub   = (it.get("pub_date") or it.get("publishedAt") or "").strip()
            if url:
                lines.append(f"<doc>[{i}]\nTitle: {title}\nPublished: {pub}\nSource: {url}\n</doc>")
        if lines:
            txt.append("\n".join(lines))
    return "\n\n".join(txt).strip()

def _use_exa() -> bool:
    return os.getenv("USE_EXA", "").lower() == "true" and bool(os.getenv("EXA_API_KEY"))

# --------------------------- Post-processing helpers ----------------------------
def _clamp01(x: float) -> float:
    return 0.0 if x < 0 else (1.0 if x > 1 else x)

def _renorm_probs(ps: list[float]) -> list[float]:
    ps = [_clamp01(p) for p in ps]
    s = sum(ps)
    if s <= 0:
        # uniform si tout est zéro
        return [1.0 / len(ps)] * len(ps)
    return [p / s for p in ps]

def _uniform(n: int) -> list[float]:
    return [1.0 / n] * n if n > 0 else []

def _allowed_option_names(question: MultipleChoiceQuestion) -> list[str]:
    # question.options est déjà l'ordre requis dans Metaculus wrapper
    return [str(o) for o in question.options]

def _mcq_to_dict(pred_list: PredictedOptionList) -> dict[str, float]:
    return {po.option_name: float(po.probability) for po in pred_list.predicted_options}

def _dict_to_predicted_options(d: dict[str, float]) -> PredictedOptionList:
    from forecasting_tools import PredictedOption, PredictedOptionList  # type: ignore
    return PredictedOptionList(predicted_options=[PredictedOption(option_name=k, probability=v) for k, v in d.items()])

def _json_only_mcq_parser(parser_llm, reasoning: str, allowed: list[str]) -> Optional[PredictedOptionList]:
    """Force le LLM parser à rendre un JSON strict si structure_output a échoué."""
    schema_hint = {
        "predicted_options": [{"option_name": o, "probability": 0.0} for o in allowed]
    }
    prompt = clean_indents(f"""
        Return ONLY valid JSON matching exactly this schema (same keys/order), no prose, no backticks:
        {json.dumps(schema_hint, ensure_ascii=False)}
        Probabilities must be numbers in [0,1] and sum to 1.
        Extract probabilities for these exact option names from the text below. If absent, infer minimal sensible distribution.
        TEXT:
        {reasoning}
    """)
    try:
        out = asyncio.get_event_loop().run_until_complete(parser_llm.invoke(prompt))  # parser_llm peut être string; ici on passe l'objet model
    except RuntimeError:
        out = parser_llm.invoke(prompt)  # type: ignore
    try:
        data = json.loads(out)
        # validation simple
        opts = data.get("predicted_options", [])
        if not isinstance(opts, list) or len(opts) != len(allowed):
            return None
        probs = [float(x.get("probability", 0.0)) for x in opts]
        probs = _renorm_probs(probs)
        for i, p in enumerate(probs):
            opts[i]["probability"] = p
        return _dict_to_predicted_options({o["option_name"]: o["probability"] for o in opts})
    except Exception:
        return None

def _calc_evidence_score(research: str) -> float:
    """Heuristique light : nombre de sources + longueur."""
    if not research:
        return 0.0
    ns = research.count("Source:")
    length = len(research)
    uniq_hosts = len(set(re.findall(r"Source:\s*(https?://[^/\s]+)", research)))
    score = 0.4 * min(ns, 8) + 0.3 * min(uniq_hosts, 8) + 0.3 * min(length / 4000, 1.0)
    # borne [0, 3.4] approx; normaliser en [0,1]
    return min(score / 3.4, 1.0)

def _postprocess_mcq(question: MultipleChoiceQuestion, pred: PredictedOptionList, research: str) -> PredictedOptionList:
    allowed = _allowed_option_names(question)
    d = _mcq_to_dict(pred)
    # Remap strict aux labels autorisés; tout le reste est perdu (ou redistribuer si besoin)
    clean = {name: d.get(name, 0.0) for name in allowed}
    # Renormalisation + clamp
    probs = [clean[k] for k in allowed]
    probs = _renorm_probs(probs)

    # Calibration (mélange convexe avec quasi-uniforme) si ON
    if CALIBRATION_ON:
        evidence = _calc_evidence_score(research)
        # faible évidence → beta plus grand
        beta = CAL_BETA * (1.0 - evidence)
        u = _uniform(len(probs))
        probs = [(1 - beta) * p + beta * u[i] for i, p in enumerate(probs)]
        probs = _renorm_probs(probs)

    return _dict_to_predicted_options({name: probs[i] for i, name in enumerate(allowed)})

def _postprocess_binary(pred: BinaryPrediction) -> float:
    p = float(pred.prediction_in_decimal)
    p = _clamp01(p)
    if CALIBRATION_ON:
        p = (1.0 - CAL_ALPHA) * p + CAL_ALPHA * PRIOR_BIN
        p = _clamp01(p)
    # éviter 0/1 durs
    eps = 1e-2
    p = min(max(p, eps), 1.0 - eps)
    return p

def _postprocess_numeric(question: NumericQuestion, dist: NumericDistribution, research: str) -> NumericDistribution:
    # 1) forcer l'ordre croissant P10<P20<...<P90 + clamp aux bornes
    percs = sorted(dist.declared_percentiles, key=lambda p: p.percentile)
    # bornes
    lower = question.nominal_lower_bound if question.nominal_lower_bound is not None else question.lower_bound
    upper = question.nominal_upper_bound if question.nominal_upper_bound is not None else question.upper_bound
    if lower is None: lower = -float("inf")
    if upper is None: upper = float("inf")

    last_val = -float("inf")
    fixed = []
    for p in percs:
        v = float(p.value)
        v = min(max(v, lower), upper)
        if v <= last_val:
            v = last_val + 1e-9  # impose strictly increasing
        fixed.append(Percentile(percentile=p.percentile, value=v))
        last_val = v

    # 2) Calibration : élargissement prudent si faible évidence
    if CALIBRATION_ON:
        evidence = _calc_evidence_score(research)
        widen = NUM_WIDEN * (1.0 - evidence)
        if widen > 0:
            # élargir autour du milieu (simple)
            p10 = next((x for x in fixed if abs(x.percentile - 0.1) < 1e-9), fixed[0])
            p90 = next((x for x in fixed if abs(x.percentile - 0.9) < 1e-9), fixed[-1])
            span = max(p90.value - p10.value, 1e-6)
            expand = span * widen
            # décale p10/p90 seulement; reinterpole le reste
            new_p10 = max(lower, p10.value - expand)
            new_p90 = min(upper, p90.value + expand)
            def interp(v, a0, a1, b0, b1):
                t = 0.5 if a1 == a0 else (v - a0) / (a1 - a0)
                return b0 + t * (b1 - b0)
            new_fixed = []
            for p in fixed:
                if p.percentile <= 0.1:
                    nv = interp(p.value, lower, p10.value, lower, new_p10)
                elif p.percentile >= 0.9:
                    nv = interp(p.value, p90.value, upper, new_p90, upper)
                else:
                    nv = interp(p.value, p10.value, p90.value, new_p10, new_p90)
                nv = min(max(nv, lower), upper)
                new_fixed.append(Percentile(percentile=p.percentile, value=nv))
            fixed = new_fixed

    # 3) Reconstruire la distribution à partir des percentiles corrigés
    return NumericDistribution.from_question(fixed, question)

# ------------------------------------ Bot ---------------------------------------
class FallTemplateBot2025(ForecastBot):
    # baisse la concurrence pour éviter les 429 AskNews
    _max_concurrent_questions = 1
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)

    async def _maybe_enrich_with_exa(self, query: str) -> str:
        if not _use_exa():
            return ""
        try:
            import aiohttp  # type: ignore
        except Exception:
            logging.warning("EXA enabled but 'aiohttp' not installed; skipping EXA enrichment.")
            return ""
        headers = {"Authorization": f"Bearer {os.getenv('EXA_API_KEY')}"}
        payload = {"query": query, "numResults": 5}
        try:
            async with aiohttp.ClientSession(headers=headers) as sess:
                async with sess.post("https://api.exa.ai/search", json=payload, timeout=30) as r:
                    r.raise_for_status()
                    data = await r.json()
        except Exception as e:
            logging.warning("EXA enrichment failed: %s", e)
            return ""
        lines = []
        for hit in data.get("results", []):
            title = (hit.get("title") or "").strip()
            url   = (hit.get("url") or "").strip()
            date  = (hit.get("publishedDate") or hit.get("score") or "")
            if url:
                lines.append(f"- {title} | {url} | {date}")
        return ("EXA Hints:\n" + "\n".join(lines)) if lines else ""

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = ""
            researcher = self.get_llm("researcher")
            logging.info("🔎 Research provider set to: %s", researcher)

            prompt = clean_indents(
                f"""
                You are an assistant to a superforecaster.
                The superforecaster will give you a question they intend to forecast on.
                To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
                You do not produce forecasts yourself.

                Question:
                {question.question_text}

                This question's outcome will be determined by the specific criteria below:
                {question.resolution_criteria}

                {question.fine_print}
                """
            )

            if isinstance(researcher, GeneralLlm):
                research = await researcher.invoke(prompt)

            elif isinstance(researcher, str) and researcher.startswith("asknews/"):
                if not _asknews_available():
                    logging.warning("AskNews creds not found; fallback → SmartSearcher.")
                    searcher = SmartSearcher(
                        model="openrouter/openai/gpt-4o-mini",
                        temperature=0,
                        num_searches_to_run=2,
                        num_sites_per_search=10,
                        use_advanced_filters=False,
                    )
                    research = await searcher.invoke(prompt)
                else:
                    try:
                        _normalize_asknews_env()
                        logging.info(
                            "AskNews creds snapshot: CID=%s SECRET?=%s CLIENT_SECRET?=%s",
                            os.getenv("ASKNEWS_CLIENT_ID"),
                            bool(os.getenv("ASKNEWS_SECRET")),
                            bool(os.getenv("ASKNEWS_CLIENT_SECRET")),
                        )
                        token = _get_asknews_token()
                        if not token:
                            raise RuntimeError("Manual AskNews OAuth did not return a token.")

                        # Profondeur
                        if researcher.endswith("news-summaries"):
                            n_articles, method, historical, hours_back = 10, "kw",  False, 24
                        elif researcher.endswith("low"):
                            n_articles, method, historical, hours_back = 8,  "both", False, 24
                        elif researcher.endswith("medium-depth"):
                            n_articles, method, historical, hours_back = 10, "both", False, 48
                        elif researcher.endswith("high-depth"):
                            n_articles, method, historical, hours_back = 10, "both", True,  24*60
                        else:
                            n_articles, method, historical, hours_back = 10, "both", False, 48

                        # 1) premier fetch (<=10) en 'both' pour tenter d'obtenir as_string
                        payload0 = _asknews_http_search(
                            query=question.question_text,
                            token=token,
                            n_articles=n_articles,
                            method=method,
                            historical=historical,
                            hours_back=hours_back,
                            return_type="both",
                            offset=0,
                        )
                        research0 = _format_asknews_payload(payload0)

                        # 2) pagination UNIQUEMENT si pas de résultats exploitables
                        research = research0
                        if not research0 and ASKNEWS_MAX_PAGES > 0:
                            items_extra = _asknews_http_search_paged(
                                query=question.question_text,
                                token=token,
                                per_page=ASKNEWS_PER_PAGE,
                                pages=ASKNEWS_MAX_PAGES,
                                method="kw",
                                historical=historical,
                                hours_back=hours_back,
                                return_type="dicts",
                            )
                            if items_extra:
                                research = _format_asknews_payload({"as_dicts": items_extra})

                        # 3) fallback deepnews si REST vide/limité
                        if not research:
                            research = _asknews_deepnews(
                                question.question_text, token,
                                search_depth=2, max_depth=4, sources=["asknews", "google"]
                            )

                        # 4) filtre domaines faibles
                        research = _filter_docs_block(research)

                        if not research:
                            raise RuntimeError("AskNews returned no results on allowed endpoints")

                    except Exception as e:
                        logging.warning("AskNews path failed (%s). Falling back to SmartSearcher.", e)
                        searcher = SmartSearcher(
                            model="openrouter/openai/gpt-4o-mini",
                            temperature=0,
                            num_searches_to_run=2,
                            num_sites_per_search=10,
                            use_advanced_filters=False,
                        )
                        research = await searcher.invoke(prompt)

            elif isinstance(researcher, str) and researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/") or "openrouter/openai/gpt-4o-mini"
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)

            elif isinstance(researcher, str) and researcher.startswith("perplexity/"):
                cite_prompt = prompt + clean_indents(
                    """
                    \n\nReturn 4–6 cited sources as lines "title | URL | date (ISO)" followed by a 150-word synthesis based only on those links.
                    Prefer primary/official sources; deduplicate domains.
                    """
                )
                research = await self.get_llm("researcher", "llm").invoke(cite_prompt)

            elif not researcher or researcher == "None":
                research = ""

            else:
                research = await self.get_llm("researcher", "llm").invoke(prompt)

            try:
                exa_hints = await self._maybe_enrich_with_exa(question.question_text)
                if exa_hints:
                    research = f"{research}\n\n{exa_hints}"
            except Exception as ex:
                logging.warning("EXA enrichment error: %s", ex)

            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}

            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning, BinaryPrediction, model=self.get_llm("parser", "llm")
        )
        decimal_pred = _postprocess_binary(binary_prediction)
        logger.info(f"Forecasted URL {question.page_url} with prediction: {decimal_pred}")
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of an scenario that results in an unexpected outcome.

            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}
            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        try:
            predicted_option_list: PredictedOptionList = await structure_output(
                text_to_structure=reasoning,
                output_type=PredictedOptionList,
                model=self.get_llm("parser", "llm"),
                additional_instructions=parsing_instructions,
            )
        except Exception as e:
            logging.warning("MCQ primary parsing failed: %s", e)
            # Fallback JSON-only
            alt = _json_only_mcq_parser(self.get_llm("parser", "llm"), reasoning, _allowed_option_names(question))
            if alt is None:
                # dernier filet de sécurité: quasi-uniforme
                d = {name: 1.0/len(question.options) for name in _allowed_option_names(question)}
                predicted_option_list = _dict_to_predicted_options(d)
            else:
                predicted_option_list = alt

        # Garde-fous + calibration
        predicted_option_list = _postprocess_mcq(question, predicted_option_list, research)
        logger.info(f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}")
        return ReasonedPrediction(prediction_value=predicted_option_list, reasoning=reasoning)

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = self._create_upper_and_lower_bound_messages(question)
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: XX
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX
            "
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        percentile_list: list[Percentile] = await structure_output(
            reasoning, list[Percentile], model=self.get_llm("parser", "llm")
        )
        prediction = NumericDistribution.from_question(percentile_list, question)
        # Garde-fous + calibration
        prediction = _postprocess_numeric(question, prediction, research)
        logger.info(f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}")
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion
    ) -> tuple[str, str]:
        upper_bound_number = (
            question.nominal_upper_bound if question.nominal_upper_bound is not None else question.upper_bound
        )
        lower_bound_number = (
            question.nominal_lower_bound if question.nominal_lower_bound is not None else question.lower_bound
        )

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number}."
        return upper_bound_message, lower_bound_message


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    litellm_logger = logging.getLogger("LiteLLM")
    litellm_logger.setLevel(logging.WARNING)
    litellm_logger.propagate = False

    class _DropOpenAI401(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return "Tracing client error 401" not in record.getMessage()

    for lg in (logging.getLogger("openai.agents"), logging.getLogger("openai")):
        lg.setLevel(logging.CRITICAL)
        lg.addFilter(_DropOpenAI401())
        lg.propagate = False

    parser = argparse.ArgumentParser(description="Run the FallTemplateBot2025 forecasting system")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="test_questions",
        help="Specify run mode",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    primary_model  = os.getenv("MODEL_PRIMARY", "openrouter/openai/gpt-4o")
    parser_model   = os.getenv("MODEL_PARSER", "openrouter/openai/gpt-4o-mini")
    summ_model     = os.getenv("MODEL_SUMMARIZER", "openrouter/openai/gpt-4o-mini")
    env_researcher = os.getenv("RESEARCHER")

    default_researcher = (
        env_researcher
        if env_researcher
        else ("asknews/deep-research/medium-depth" if _asknews_available()
              else "smart-searcher/openai/gpt-4o-mini")
    )

    template_bot = FallTemplateBot2025(
        research_reports_per_question=2,
        predictions_per_research_report=3,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=True,  # mets True quand tu veux soumettre
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        llms={
            "default": GeneralLlm(
                model=primary_model,
                temperature=0.2,
                timeout=int(os.getenv("HTTP_TIMEOUT_SECONDS", "60")),
                allowed_tries=2,
            ),
            "summarizer":   summ_model,
            "parser":       parser_model,
            "researcher":   default_researcher,
        },
    )

    if run_mode == "tournament":
        seasonal_tournament_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                MetaculusApi.CURRENT_AI_COMPETITION_ID, return_exceptions=True
            )
        )
        minibench_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                MetaculusApi.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        )
        forecast_reports = seasonal_tournament_reports + minibench_reports

    elif run_mode == "metaculus_cup":
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                MetaculusApi.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )

    elif run_mode == "test_questions":
        EXAMPLE_QUESTIONS = [
            "https://www.metaculus.com/questions/578/human-extinction-by-2100/",
            "https://www.metaculus.com/questions/14333/age-of-oldest-human-as-of-2100/",
            "https://www.metaculus.com/questions/22427/number-of-new-leading-ai-labs/",
        ]
        template_bot.skip_previously_forecasted_questions = False
        questions = [MetaculusApi.get_question_by_url(url) for url in EXAMPLE_QUESTIONS]
        forecast_reports = asyncio.run(
            template_bot.forecast_questions(questions, return_exceptions=True)
        )

    template_bot.log_report_summary(forecast_reports)
