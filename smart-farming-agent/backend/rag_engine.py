"""
rag_engine.py
-------------
Retrieval-Augmented Generation (RAG) engine for the Smart Farming Agent.
Uses a simple in-memory vector store built on sentence similarity so the
system runs without an external vector DB.  Swap the _embed() function
for a real embedding model when scaling up.
"""

import os
import math
import re
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Knowledge base – crop / soil / pest / treatment facts
# Each document is a dict with "id", "text", and "tags" (for filtering).
# ---------------------------------------------------------------------------
KNOWLEDGE_BASE: List[dict] = [
    # ── Crops ──────────────────────────────────────────────────────────────
    {
        "id": "crop_wheat_1",
        "tags": ["wheat", "crop"],
        "text": (
            "Wheat grows best in well-drained loamy soils with a pH of 6.0–7.0. "
            "Optimal temperature range is 15–24 °C during growing season. "
            "Requires 450–650 mm of rainfall or equivalent irrigation. "
            "Sow at 100–120 kg/ha seed rate. Harvest at 13% moisture."
        ),
    },
    {
        "id": "crop_rice_1",
        "tags": ["rice", "crop"],
        "text": (
            "Rice prefers clay or clay-loam soils that retain water. "
            "Flooded paddy cultivation keeps weeds suppressed. "
            "Temperature 20–35 °C is ideal; sensitive to frost. "
            "Requires 1200–1800 mm water over the season. "
            "Transplant 25–30-day-old seedlings at 20×15 cm spacing."
        ),
    },
    {
        "id": "crop_maize_1",
        "tags": ["maize", "corn", "crop"],
        "text": (
            "Maize (corn) thrives in deep, fertile, well-drained soils. "
            "Optimal pH 5.8–7.0. Temperature 18–32 °C. "
            "Requires 500–800 mm well-distributed rainfall. "
            "Plant at 75×25 cm spacing for grain, 60×20 cm for silage. "
            "Nitrogen-demanding: apply 120–200 kg N/ha in split doses."
        ),
    },
    {
        "id": "crop_soybean_1",
        "tags": ["soybean", "legume", "crop"],
        "text": (
            "Soybean fixes atmospheric nitrogen via Bradyrhizobium japonicum. "
            "Prefers well-drained loam, pH 6.0–6.8. "
            "Seed inoculation doubles yield on new fields. "
            "Requires 450–700 mm rain. Plant 5 cm deep at 5 cm in-row spacing."
        ),
    },
    # ── Fertilizers ─────────────────────────────────────────────────────────
    {
        "id": "fert_npk_1",
        "tags": ["fertilizer", "npk", "nitrogen"],
        "text": (
            "NPK 20-20-20 is a balanced all-purpose fertilizer suitable for "
            "most field crops. Apply 200–300 kg/ha at sowing. "
            "Top-dress with urea (46% N) at 60–70 days after sowing for "
            "nitrogen-hungry crops like maize and wheat."
        ),
    },
    {
        "id": "fert_organic_1",
        "tags": ["fertilizer", "organic", "compost"],
        "text": (
            "Farm yard manure (FYM) applied at 10–15 t/ha improves soil "
            "organic matter, water retention, and microbial activity. "
            "Vermicompost at 2–4 t/ha is a high-quality organic substitute. "
            "Combine organic and inorganic fertilizers for integrated nutrition."
        ),
    },
    # ── Pests ───────────────────────────────────────────────────────────────
    {
        "id": "pest_aphid_1",
        "tags": ["pest", "aphid", "insect"],
        "text": (
            "Aphids are small sap-sucking insects found on leaf undersides. "
            "They excrete honeydew, promoting sooty mould. "
            "Natural enemies: ladybirds, lacewings, parasitic wasps. "
            "Chemical control: imidacloprid 17.8 SL at 0.3 mL/L or "
            "dimethoate 30 EC at 1 mL/L. Spray in early morning."
        ),
    },
    {
        "id": "pest_stem_borer_1",
        "tags": ["pest", "stem borer", "larvae"],
        "text": (
            "Stem borers (Chilo partellus in maize/sorghum) create 'dead heart' "
            "and 'white ear' symptoms. "
            "Biological control: Trichogramma egg parasitoid releases. "
            "Chemical: chlorpyrifos 20 EC at 2.5 mL/L into leaf whorl. "
            "Pheromone traps help monitor adult moth populations."
        ),
    },
    {
        "id": "pest_rust_1",
        "tags": ["disease", "rust", "fungal", "wheat"],
        "text": (
            "Wheat rust (yellow, brown, black stripe rust) causes pustules on "
            "leaves and stems. Favoured by humid, cool to warm conditions. "
            "Resistant varieties are the first line of defence. "
            "Fungicide: propiconazole 25 EC at 0.1% or tebuconazole 250 EW. "
            "Apply at first sign; repeat 14 days later if needed."
        ),
    },
    {
        "id": "pest_blight_1",
        "tags": ["disease", "blight", "fungal", "potato", "tomato"],
        "text": (
            "Late blight (Phytophthora infestans) causes dark water-soaked "
            "lesions on leaves; white sporulation visible in humid weather. "
            "Destroy infected material immediately. "
            "Preventive fungicides: mancozeb 75 WP at 2 g/L or metalaxyl-M. "
            "Spray every 7–10 days during high-risk periods."
        ),
    },
    # ── Irrigation ──────────────────────────────────────────────────────────
    {
        "id": "irr_drip_1",
        "tags": ["irrigation", "drip", "water"],
        "text": (
            "Drip irrigation delivers water directly to the root zone, "
            "reducing evaporation losses by up to 50%. "
            "Recommended for vegetables, orchards, and row crops. "
            "Fertigation through drip lines improves nutrient use efficiency. "
            "Maintain dripper pressure at 0.8–1.2 bar."
        ),
    },
    {
        "id": "irr_schedule_1",
        "tags": ["irrigation", "schedule", "crop water"],
        "text": (
            "Critical irrigation stages: for wheat – crown root initiation "
            "(21 DAS), tillering (45 DAS), jointing (65 DAS), grain filling "
            "(85 DAS). For rice – transplanting, tillering, panicle initiation, "
            "and milking stages. Monitor soil moisture (below 50% field capacity "
            "triggers the next irrigation event)."
        ),
    },
    # ── Market / Prices ──────────────────────────────────────────────────────
    {
        "id": "market_general_1",
        "tags": ["market", "price", "demand"],
        "text": (
            "Commodity prices are driven by supply/demand, weather events, "
            "export/import policies, and fuel costs. "
            "Farmers can hedge price risk using futures contracts or "
            "forward contracts with processors. "
            "Monitor USDA WASDE, FAO food price index for global trends."
        ),
    },
    # ── Government Advisories ────────────────────────────────────────────────
    {
        "id": "gov_advisory_1",
        "tags": ["advisory", "government", "subsidy"],
        "text": (
            "Many governments offer input subsidies (fertilizer, seed, water), "
            "crop insurance (PMFBY in India, FCIC in USA), and minimum support "
            "prices (MSP). Farmers should register on their national agriculture "
            "portal to access e-KYC-linked benefit transfers and advisory SMS."
        ),
    },
    {
        "id": "gov_advisory_2",
        "tags": ["advisory", "government", "climate"],
        "text": (
            "Agrometeorological advisories are issued by national weather services "
            "weekly. Advisories cover sowing windows, pest outbreak warnings, "
            "cold/heat wave alerts, and harvest weather windows. "
            "Subscribe to IMD Meghdoot app or NOAA climate.gov for free alerts."
        ),
    },
]

# ---------------------------------------------------------------------------
# Minimal TF-IDF-style embedding (no external dependency required)
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> List[str]:
    """Lower-case, strip punctuation, split on whitespace."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _build_vocab(docs: List[str]) -> List[str]:
    vocab = set()
    for d in docs:
        vocab.update(_tokenise(d))
    return sorted(vocab)


def _tf(tokens: List[str], vocab: List[str]) -> List[float]:
    counts = {t: tokens.count(t) for t in set(tokens)}
    total = len(tokens) or 1
    return [counts.get(v, 0) / total for v in vocab]


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb + 1e-9)


class RAGEngine:
    """
    Lightweight RAG engine.
    Call .query(question, top_k) to retrieve the most relevant passages.
    """

    def __init__(self):
        self._docs = KNOWLEDGE_BASE
        all_texts = [d["text"] for d in self._docs]
        self._vocab = _build_vocab(all_texts)
        self._vectors = [_tf(_tokenise(t), self._vocab) for t in all_texts]

    def query(self, question: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Returns list of (text, score) tuples ordered by relevance.
        """
        q_vec = _tf(_tokenise(question), self._vocab)
        scored = [
            (self._docs[i]["text"], _cosine(q_vec, self._vectors[i]))
            for i in range(len(self._docs))
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def query_by_tags(self, tags: List[str], top_k: int = 3) -> List[str]:
        """
        Returns documents matching any of the given tags.
        """
        matched = [
            d["text"]
            for d in self._docs
            if any(tag in d["tags"] for tag in tags)
        ]
        return matched[:top_k]


# Module-level singleton
rag = RAGEngine()
