"""Fast, domain-neutral NLP query analyzer, spelling normalizer, intent detector & query expander.

Improves natural language understanding for:
- What / Why / When / Where / Who / How questions
- Informal English, contractions, abbreviations, UK/US spelling variants, grammatical mistakes
- Comparisons (extracts both entities for balanced dual-entity retrieval)
- Process / lifecycle / stage questions
- Multi-passage & table-lookup questions
- Contextual follow-up detection (triggers LLM rewriting ONLY when actually needed)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# Normalize UK/US spelling variants, typos, contractions & common abbreviations
_NORMALIZATION_MAP = [
    (r"\bregularisation\b", "regularization"),
    (r"\bregularise\b", "regularize"),
    (r"\bregularised\b", "regularized"),
    (r"\boptimisation\b", "optimization"),
    (r"\boptimise\b", "optimize"),
    (r"\boptimiser\b", "optimizer"),
    (r"\bgeneralisation\b", "generalization"),
    (r"\bgeneralise\b", "generalize"),
    (r"\bnormalisation\b", "normalization"),
    (r"\bnormalise\b", "normalize"),
    (r"\bunauthorised\b", "unauthorized"),
    (r"\bauthorise\b", "authorize"),
    (r"\borganisation\b", "organization"),
    (r"\bfavourable\b", "favorable"),
    (r"\bbehaviour\b", "behavior"),
    (r"\banalyse\b", "analyze"),
    (r"\bsummarise\b", "summarize"),
    (r"\bminimise\b", "minimize"),
    (r"\bmaximise\b", "maximize"),
    (r"\bcounselling\b", "counseling"),
    (r"\bprogramme\b", "program"),
    (r"\bdiff\b", "difference"),
    (r"\bbtw\b", "between"),
    (r"\bvs\.?\b", "versus"),
    (r"\bw/\b", "with"),
    (r"\bdont\b|\bdon't\b", "do not"),
    (r"\bcant\b|\bcan't\b", "cannot"),
    (r"\bdoesnt\b|\bdoesn't\b", "does not"),
    (r"\bwont\b|\bwon't\b", "will not"),
    (r"\bwhats\b|\bwhat's\b", "what is"),
    (r"\bwhys\b", "why is"),
    (r"\bhows\b", "how is"),
    (r"\bdl\b", "deep learning"),
    (r"\bml\b", "machine learning"),
    (r"\bnn\b|\bnns\b", "neural network"),
    (r"\bcnn\b", "convolutional neural network"),
    (r"\brnn\b", "recurrent neural network"),
    (r"\bllm\b", "large language model"),
    (r"\bbackprop\b", "backpropagation"),
    (r"\bsgd\b", "stochastic gradient descent"),
    (r"\bsem\b", "semester"),
    (r"\bexams\b", "examinations"),
    (r"\bexam\b", "examination"),
    (r"\batt\b", "attendance"),
    (r"\boverfiting\b|\boverfittng\b", "overfitting"),
    (r"\breq\b|\breqd\b", "required"),
    (r"\bmin\b", "minimum"),
    (r"\bmax\b", "maximum"),
    (r"\belig\b", "eligible"),
    (r"\binfo\b", "information"),
    (r"\bplz\b|\bpls\b", "please"),
    (r"\bu\b", "you"),
]

_NORMALIZATION_COMPILED = [(re.compile(pat, re.IGNORECASE), repl) for pat, repl in _NORMALIZATION_MAP]

_PRONOUN_FOLLOWUP_RE = re.compile(
    r"\b(?:it|its|itself|this|that|these|those|they|them|their|theirs|same|above|previous|former|latter)\b",
    re.IGNORECASE,
)
_FOLLOWUP_PHRASE_RE = re.compile(
    r"^(?:and\b|also\b|what about\b|how about\b|what if\b|then\b|why\??$|how\??$|more\b|explain more|examples?\??$|types?\??$|advantages?\??$|disadvantages?\??$|limitations?\??$)",
    re.IGNORECASE,
)

# Comparison entity extraction patterns
_COMPARE_PATTERNS = [
    re.compile(r"(?:difference|differences|compare|comparison|distinguish|contrast)\s+between\s+(.+?)\s+(?:and|versus|vs\.?)\s+([^?.!]+)", re.IGNORECASE),
    re.compile(r"(.+?)\s+(?:versus|vs\.?)\s+([^?.!]+)", re.IGNORECASE),
    re.compile(r"how\s+(?:is|are|does)\s+(.+?)\s+different\s+from\s+([^?.!]+)", re.IGNORECASE),
]

# Intent detection regexes (ordered from most specific to general)
_TABLE_RE = re.compile(
    r"\b(?:table|grade point|letter grade|marks range|score range|grading scale|slab|matrix|schedule|fee table|credit limit|weightage)\b",
    re.IGNORECASE,
)
_LIFECYCLE_RE = re.compile(
    r"\b(?:lifecycle|life cycle|stages?|phases?|pipeline|workflow|process|steps?|sequence|end[- ]to[- ]end|training architecture)\b",
    re.IGNORECASE,
)
_WHY_RE = re.compile(
    r"\b(?:why|purpose|reason|reasons|benefit|benefits|advantage|advantages|need for|important|importance|motivation|used for|help|helps|prevent|prevents|role of)\b",
    re.IGNORECASE,
)
_LIST_TYPES_RE = re.compile(
    r"\b(?:types of|kinds of|categories|classification|classes of|methods of|techniques|approaches|examples of|list|enumerate|what are the)\b",
    re.IGNORECASE,
)
_HOW_RE = re.compile(
    r"\b(?:how does|how do|how is|how are|how to|how can|working of|mechanism|works|work|calculated?|computed?|algorithm)\b",
    re.IGNORECASE,
)
_FACTUAL_RE = re.compile(
    r"\b(?:minimum|maximum|eligible|eligibility|penalty|penalties|punishment|limit|limits|can i|if i|when|who|where|how many|how much|percentage|required|needed to pass|criteria|condition|conditions|effect|allowed)\b",
    re.IGNORECASE,
)
_DEF_RE = re.compile(
    r"^\s*(?:what is|what are|define|definition of|meaning of|explain|describe)\b",
    re.IGNORECASE,
)

# Domain-neutral synonym / concept expansions (ONLY used as supplementary query terms)
_INTENT_EXPANSIONS = {
    "lifecycle_process": "stages phases steps workflow pipeline sequence procedure architecture",
    "why_reason": "purpose reason benefit advantage prevents reduces improves motivation",
    "how_mechanism": "procedure process steps method algorithm working calculation",
    "list_types": "types categories methods techniques approaches variants examples",
    "comparison": "difference contrast versus compare distinguish",
    "table_lookup": "table scale range points marks criteria",
}

INTENT_STYLE_GUIDANCE = {
    "lifecycle_process": (
        "The user is asking for a PROCESS or LIFECYCLE. Identify every distinct stage/phase present in the evidence, "
        "present them in chronological sequence as a numbered list, and explain the purpose of each stage concisely. "
        "Do NOT replace the stages with generic history or overview."
    ),
    "comparison": (
        "The user is asking for a COMPARISON. Explicitly address BOTH items using evidence from the passages. "
        "Present the key differences clearly using a compact Markdown table followed by a 1-2 sentence takeaway. "
        "If the documents only cover one of the items, state clearly which one is missing."
    ),
    "why_reason": (
        "The user is asking WHY / the PURPOSE or BENEFIT. Lead immediately with the core reason(s) and problem it solves, "
        "then list supporting techniques, mechanisms, or effects found in the evidence as concise bullets."
    ),
    "how_mechanism": (
        "The user is asking HOW something works or is done. Provide a clear, direct step-by-step explanation "
        "grounded in the exact steps, rules, formulas, or mechanisms from the evidence."
    ),
    "list_types": (
        "The user is asking for TYPES, CATEGORIES, METHODS, or EXAMPLES. List each distinct item clearly with a "
        "concise 1-line explanation grounded in the passages. Avoid vague filler."
    ),
    "factual_condition": (
        "The user is asking a SPECIFIC FACTUAL, NUMERIC, or CONDITIONAL question. Give the exact direct answer "
        "(numbers, thresholds, conditions, eligibility, exceptions) in the very first sentence, then summarize any "
        "conditions or required actions concisely."
    ),
    "table_lookup": (
        "The user is asking for a TABLE value or structured scale. Read the matching row and column carefully "
        "and state the exact value(s) first, quoting any accompanying rule or threshold."
    ),
    "definition": (
        "Give a clear, direct definition in 1-2 plain-English sentences first, then add 2-4 essential key points "
        "from the evidence (no generic filler or unrelated history)."
    ),
}


@dataclass
class QueryAnalysis:
    original_query: str
    normalized_query: str
    intent: str
    expected_answer_type: str
    needs_llm_rewrite: bool
    entities: List[str] = field(default_factory=list)
    sub_queries: List[str] = field(default_factory=list)
    expanded_query: str = ""
    style_guidance: str = ""


def normalize_text(text: str) -> str:
    """Normalize spelling variants, contractions, and common abbreviations without altering meaning."""
    out = re.sub(r"\s+", " ", (text or "")).strip()
    for pat, repl in _NORMALIZATION_COMPILED:
        out = pat.sub(repl, out)
    # Clean trailing filler like "in brief", "plz explain"
    return re.sub(r"\s+", " ", out).strip()


def _clean_entity(raw: str) -> str:
    cleaned = re.sub(
        r"\b(?:in\s+(?:terms\s+of|detail|short|additional\s+credits?.*)|please|explain|the|a|an)\b",
        " ",
        raw,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ?.,:;\"'")
    return cleaned[:80]


def _extract_comparison_entities(norm_q: str) -> List[str]:
    for pat in _COMPARE_PATTERNS:
        m = pat.search(norm_q)
        if m:
            e1 = _clean_entity(m.group(1))
            e2 = _clean_entity(m.group(2))
            if len(e1) >= 2 and len(e2) >= 2 and e1.lower() != e2.lower():
                return [e1, e2]
    return []


def _needs_llm_rewrite(original_q: str, has_history: bool) -> bool:
    if not has_history:
        return False
    ql = original_q.strip()
    if _PRONOUN_FOLLOWUP_RE.search(ql):
        return True
    if _FOLLOWUP_PHRASE_RE.search(ql):
        return True
    if len(ql.split()) <= 6:
        return True
    return False


def analyze_query(question: str, has_history: bool = False) -> QueryAnalysis:
    """Classify intent, extract comparison entities, detect follow-ups & build smart retrieval queries."""
    orig = re.sub(r"\s+", " ", (question or "")).strip()
    norm = normalize_text(orig)
    needs_rewrite = _needs_llm_rewrite(orig, has_history)

    entities: List[str] = []
    comp_entities = _extract_comparison_entities(norm)
    if comp_entities:
        intent = "comparison"
        ans_type = "Structured comparison (table + key differences)"
        entities = comp_entities
    elif _TABLE_RE.search(norm):
        intent = "table_lookup"
        ans_type = "Exact table value & rule"
    elif _LIFECYCLE_RE.search(norm):
        intent = "lifecycle_process"
        ans_type = "Ordered stages/phases with purpose"
    elif _WHY_RE.search(norm):
        intent = "why_reason"
        ans_type = "Reasons, purpose & supporting techniques"
    elif _HOW_RE.search(norm):
        intent = "how_mechanism"
        ans_type = "Step-by-step mechanism/procedure"
    elif _LIST_TYPES_RE.search(norm) and not re.search(r"\b(?:what are the conditions|what are the penalties|what are the rules|minimum|maximum)\b", norm, re.I):
        intent = "list_types"
        ans_type = "Structured list of types/methods/examples"
    elif _FACTUAL_RE.search(norm):
        intent = "factual_condition"
        ans_type = "Direct factual answer with exact conditions/numbers"
    elif _DEF_RE.search(norm):
        intent = "definition"
        ans_type = "Direct definition + essential points"
    else:
        intent = "definition"
        ans_type = "Direct, evidence-grounded answer"

    # Build targeted sub-queries (NO blind domain suffixes like "academic regulations"!)
    sub_queries: List[str] = [norm]
    if intent == "comparison" and len(entities) == 2:
        sub_queries.append(entities[0])
        sub_queries.append(entities[1])
    elif orig.lower() != norm.lower():
        sub_queries.append(orig)

    # Light conceptual expansion only for process/why/how/list intents (never pollutes exact factual queries)
    expansion = _INTENT_EXPANSIONS.get(intent, "")
    if intent in {"lifecycle_process", "why_reason", "list_types"} and expansion:
        # Keep only compact targeted expansion words (first 4)
        exp_words = " ".join(expansion.split()[:4])
        expanded_query = f"{norm} {exp_words}".strip()
    else:
        expanded_query = norm

    # Preserve compound "and" sub-questions if long (e.g., "what is X and when can Y be used?")
    if intent != "comparison" and " and " in norm.lower() and "?" in norm:
        clauses = [c.strip(" ?") for c in re.split(r"\?\s+|\band\s+(?=(?:when|where|how|why|who|what|does|is|are|can|will)\b)", norm, flags=re.I) if len(c.strip()) > 12]
        for cl in clauses[:2]:
            if cl.lower() not in {sq.lower() for sq in sub_queries}:
                sub_queries.append(cl)

    return QueryAnalysis(
        original_query=orig,
        normalized_query=norm,
        intent=intent,
        expected_answer_type=ans_type,
        needs_llm_rewrite=needs_rewrite,
        entities=entities,
        sub_queries=sub_queries[:4],
        expanded_query=expanded_query,
        style_guidance=INTENT_STYLE_GUIDANCE.get(intent, INTENT_STYLE_GUIDANCE["definition"]),
    )
