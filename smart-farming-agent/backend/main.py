"""
main.py
-------
FastAPI backend for the AI Smart Farming Agent.

Endpoints:
  POST /api/chat          – RAG + IBM Granite chat
  POST /api/image-analyze – Crop image pest/disease detection
  GET  /api/weather       – Weather forecast (Open-Meteo, no key needed)
  GET  /api/irrigation    – Irrigation schedule recommendation
  GET  /api/fertilizer    – Fertilizer suggestion by crop + soil
  GET  /api/market        – Mock market prices + demand forecast
  GET  /api/advisories    – Government agricultural advisories
  GET  /api/health        – Health check
"""

import os
import io
import base64
import logging
import httpx
from datetime import datetime, timedelta
from typing import Optional, List

from fastapi import FastAPI, HTTPException, File, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from rag_engine import rag
from watsonx_client import watsonx

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Smart Farming Agent",
    description="Powered by IBM watsonx Orchestrate & IBM Granite Models",
    version="1.0.0",
)

# Allow the frontend (any origin in dev; restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str          # "user" | "assistant"
    content: str

class ChatRequest(BaseModel):
    message: str
    history: Optional[List[ChatMessage]] = []

class ChatResponse(BaseModel):
    reply: str
    sources: List[str] = []

# ---------------------------------------------------------------------------
# Helper: build RAG-augmented prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are AgriBot, an expert AI farming assistant powered by IBM Granite. "
    "You help farmers with crop management, fertilizers, pest control, "
    "irrigation scheduling, market insights, and government advisories. "
    "Always give practical, actionable advice. Be concise but thorough. "
    "If relevant context is provided, use it in your answer.\n\n"
)

def build_prompt(question: str, context_passages: List[str], history: List[ChatMessage]) -> str:
    """
    Construct the full prompt for IBM Granite including system instructions,
    conversation history, retrieved context, and the user question.
    """
    prompt = SYSTEM_PROMPT

    # Add retrieved RAG context
    if context_passages:
        prompt += "### Relevant Knowledge Base Context:\n"
        for i, passage in enumerate(context_passages, 1):
            prompt += f"{i}. {passage}\n"
        prompt += "\n"

    # Add conversation history (last 6 turns to stay within token limits)
    if history:
        prompt += "### Conversation History:\n"
        for msg in history[-6:]:
            role_label = "Farmer" if msg.role == "user" else "AgriBot"
            prompt += f"{role_label}: {msg.content}\n"
        prompt += "\n"

    # The actual question
    prompt += f"### Current Question:\nFarmer: {question}\nAgriBot:"
    return prompt

# ---------------------------------------------------------------------------
# POST /api/chat
# ---------------------------------------------------------------------------
@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main conversational endpoint.
    1. Retrieves relevant passages from the RAG knowledge base.
    2. Builds a prompt and sends it to IBM Granite via watsonx.ai.
    3. Returns the AI-generated reply along with source passages.
    """
    question = request.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    # RAG retrieval — top 3 relevant passages
    retrieved = rag.query(question, top_k=3)
    passages  = [text for text, score in retrieved if score > 0.01]

    # Build prompt and call IBM Granite
    prompt = build_prompt(question, passages, request.history or [])
    reply  = watsonx.generate(prompt, max_tokens=600, temperature=0.7)

    return ChatResponse(reply=reply, sources=passages[:2])  # return top 2 sources

# ---------------------------------------------------------------------------
# POST /api/image-analyze
# ---------------------------------------------------------------------------
@app.post("/api/image-analyze")
async def analyze_image(file: UploadFile = File(...)):
    """
    Accepts an uploaded crop image and returns pest/disease detection results.
    In production, connect to IBM Visual Insights or a fine-tuned vision model.
    Here we demonstrate the full pipeline with a structured Granite text prompt.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    # Read image bytes (would be sent to a vision API in production)
    image_bytes = await file.read()
    image_size  = len(image_bytes)

    # Simulate vision analysis with a detailed diagnostic prompt
    filename = file.filename or "crop_image"
    analysis_prompt = (
        f"{SYSTEM_PROMPT}"
        f"A farmer has uploaded a crop image named '{filename}' "
        f"({image_size // 1024} KB) for disease/pest analysis.\n\n"
        "Provide a thorough diagnostic response including:\n"
        "1. **Likely Pest / Disease** – name and scientific name\n"
        "2. **Symptoms Description** – what to look for\n"
        "3. **Severity Assessment** – mild / moderate / severe\n"
        "4. **Immediate Actions** – what to do in the next 24–48 hours\n"
        "5. **Chemical Treatment** – product, dose, method\n"
        "6. **Biological / Organic Options**\n"
        "7. **Prevention** – cultural practices for next season\n"
        "Answer as if you have examined the image."
    )

    diagnosis = watsonx.generate(analysis_prompt, max_tokens=700, temperature=0.5)

    return {
        "filename":  filename,
        "file_size": image_size,
        "diagnosis": diagnosis,
        "timestamp": datetime.utcnow().isoformat(),
    }

# ---------------------------------------------------------------------------
# GET /api/weather
# ---------------------------------------------------------------------------
@app.get("/api/weather")
async def get_weather(
    lat:  float = Query(default=20.5937,  description="Latitude"),
    lon:  float = Query(default=78.9629,  description="Longitude"),
    days: int   = Query(default=7,        ge=1, le=16, description="Forecast days"),
):
    """
    Fetches a free weather forecast from Open-Meteo (no API key required).
    Returns temperature, precipitation, wind speed, and agri-relevant indices.
    """
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,"
        "windspeed_10m_max,et0_fao_evapotranspiration"
        f"&forecast_days={days}&timezone=auto"
    )

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Weather API error: {exc}")

    daily  = data.get("daily", {})
    dates  = daily.get("time", [])
    t_max  = daily.get("temperature_2m_max", [])
    t_min  = daily.get("temperature_2m_min", [])
    rain   = daily.get("precipitation_sum", [])
    wind   = daily.get("windspeed_10m_max", [])
    et0    = daily.get("et0_fao_evapotranspiration", [])

    forecast = []
    for i in range(len(dates)):
        forecast.append({
            "date":          dates[i],
            "temp_max_c":    t_max[i],
            "temp_min_c":    t_min[i],
            "rain_mm":       rain[i],
            "wind_kmh":      wind[i],
            "et0_mm":        et0[i],            # reference evapotranspiration
            "farming_note":  _weather_note(rain[i], t_max[i]),
        })

    return {
        "location": {"lat": lat, "lon": lon},
        "unit":     data.get("daily_units", {}),
        "forecast": forecast,
    }


def _weather_note(rain_mm: Optional[float], t_max: Optional[float]) -> str:
    """Generate a brief farming advisory based on daily weather values."""
    notes = []
    if rain_mm is not None:
        if rain_mm > 20:
            notes.append("Heavy rain — delay field operations; check drainage.")
        elif rain_mm > 5:
            notes.append("Moderate rain — may reduce irrigation need.")
        else:
            notes.append("Dry day — consider irrigation if soil moisture is low.")
    if t_max is not None:
        if t_max > 38:
            notes.append("Heat stress risk — irrigate in the early morning.")
        elif t_max < 10:
            notes.append("Cold risk — protect seedlings with mulch.")
    return " ".join(notes) or "Normal conditions."

# ---------------------------------------------------------------------------
# GET /api/irrigation
# ---------------------------------------------------------------------------
@app.get("/api/irrigation")
async def get_irrigation(
    crop:       str   = Query(default="wheat",  description="Crop name"),
    days_sown:  int   = Query(default=30,       description="Days after sowing"),
    soil_type:  str   = Query(default="loam",   description="Soil type"),
    rain_7d_mm: float = Query(default=0.0,      description="Rainfall last 7 days (mm)"),
):
    """
    Recommends an irrigation schedule using RAG knowledge base + IBM Granite.
    """
    # Retrieve irrigation knowledge
    passages = rag.query_by_tags(["irrigation", "schedule"], top_k=2)

    prompt = (
        f"{SYSTEM_PROMPT}"
        f"Crop: {crop}\n"
        f"Days after sowing: {days_sown}\n"
        f"Soil type: {soil_type}\n"
        f"Rainfall in last 7 days: {rain_7d_mm} mm\n\n"
        "Relevant knowledge:\n" + "\n".join(passages) + "\n\n"
        "Provide a precise irrigation recommendation covering:\n"
        "1. Whether to irrigate now (yes/no and why)\n"
        "2. How much water to apply (mm or minutes for drip)\n"
        "3. Best time of day\n"
        "4. Next 2 upcoming critical irrigation dates\n"
        "5. Water-saving tip"
    )

    advice = watsonx.generate(prompt, max_tokens=400, temperature=0.4)

    return {
        "crop":        crop,
        "days_sown":   days_sown,
        "soil_type":   soil_type,
        "rain_7d_mm":  rain_7d_mm,
        "recommendation": advice,
        "timestamp":   datetime.utcnow().isoformat(),
    }

# ---------------------------------------------------------------------------
# GET /api/fertilizer
# ---------------------------------------------------------------------------
@app.get("/api/fertilizer")
async def get_fertilizer(
    crop:       str = Query(default="maize",   description="Crop name"),
    soil_type:  str = Query(default="loam",    description="Soil type"),
    soil_ph:    float = Query(default=6.5,     description="Soil pH"),
    growth_stage: str = Query(default="sowing", description="Growth stage"),
):
    """
    Recommends fertilizers based on crop, soil, and growth stage.
    Augmented with RAG passages about fertilizer best practices.
    """
    passages = rag.query(f"fertilizer {crop} {soil_type}", top_k=2)
    context  = "\n".join(p for p, _ in passages)

    prompt = (
        f"{SYSTEM_PROMPT}"
        f"Crop: {crop} | Soil: {soil_type} | pH: {soil_ph} | Stage: {growth_stage}\n\n"
        f"Relevant knowledge:\n{context}\n\n"
        "Provide a fertilizer recommendation covering:\n"
        "1. Macronutrients (N-P-K) – type, dose (kg/ha), timing\n"
        "2. Micronutrients if deficiency likely\n"
        "3. Organic amendment suggestion\n"
        "4. Application method (broadcast/band/foliar)\n"
        "5. pH correction if needed"
    )

    recommendation = watsonx.generate(prompt, max_tokens=450, temperature=0.4)

    return {
        "crop":            crop,
        "soil_type":       soil_type,
        "soil_ph":         soil_ph,
        "growth_stage":    growth_stage,
        "recommendation":  recommendation,
        "timestamp":       datetime.utcnow().isoformat(),
    }

# ---------------------------------------------------------------------------
# GET /api/market
# ---------------------------------------------------------------------------
@app.get("/api/market")
async def get_market_prices(
    crop: str = Query(default="wheat", description="Crop name"),
):
    """
    Returns current (mock) market prices and a 4-week demand forecast.
    In production, connect to a commodity price data provider (e.g., Quandl,
    Agmarknet, USDA API).
    """
    import random
    random.seed(hash(crop) % 1000)      # reproducible mock per crop

    base_price = {
        "wheat":    220, "rice": 350, "maize": 180,
        "soybean":  450, "cotton": 680, "sugarcane": 35,
    }.get(crop.lower(), 200)

    # Generate 4-week price forecast with slight random walk
    forecast = []
    price = base_price
    for week in range(1, 5):
        delta      = random.uniform(-5, 8)
        price      = round(price + delta, 2)
        demand_idx = round(random.uniform(0.85, 1.15), 2)   # 1.0 = normal
        forecast.append({
            "week":       f"Week {week}",
            "price_usd_per_tonne": price,
            "demand_index": demand_idx,
            "signal":     "BUY" if demand_idx > 1.05 else ("HOLD" if demand_idx > 0.95 else "SELL"),
        })

    # RAG-backed market commentary
    passages = rag.query(f"market price {crop} demand forecast", top_k=2)
    context  = "\n".join(p for p, _ in passages)
    prompt   = (
        f"{SYSTEM_PROMPT}"
        f"Crop: {crop}\nCurrent base price: ${base_price}/tonne\n\n"
        f"Context:\n{context}\n\n"
        "Give a 3-sentence market outlook for this crop including risk factors."
    )
    commentary = watsonx.generate(prompt, max_tokens=200, temperature=0.6)

    return {
        "crop":        crop,
        "base_price":  base_price,
        "currency":    "USD/tonne",
        "forecast":    forecast,
        "commentary":  commentary,
        "source":      "Demo data – connect commodity API for live prices",
        "timestamp":   datetime.utcnow().isoformat(),
    }

# ---------------------------------------------------------------------------
# GET /api/advisories
# ---------------------------------------------------------------------------
@app.get("/api/advisories")
async def get_advisories(
    country: str = Query(default="IN", description="ISO country code"),
    crop:    str = Query(default="",   description="Optional crop filter"),
):
    """
    Returns government agricultural advisories.
    Combines RAG knowledge with Granite-generated region-specific advice.
    """
    tags     = ["advisory", "government"]
    passages = rag.query_by_tags(tags, top_k=3)

    prompt = (
        f"{SYSTEM_PROMPT}"
        f"Country: {country} | Crop filter: {crop or 'all crops'}\n\n"
        f"Relevant knowledge:\n" + "\n".join(passages) + "\n\n"
        "List 5 current government agricultural advisories covering:\n"
        "1. Subsidy/scheme available\n"
        "2. Crop insurance information\n"
        "3. Climate/weather advisory\n"
        "4. Digital agriculture portal to register on\n"
        "5. Helpline / extension service contact"
    )

    advisories_text = watsonx.generate(prompt, max_tokens=500, temperature=0.3)

    return {
        "country":    country,
        "crop_filter": crop or "all",
        "advisories": advisories_text,
        "sources":    passages,
        "timestamp":  datetime.utcnow().isoformat(),
    }

# ---------------------------------------------------------------------------
# GET /api/health
# ---------------------------------------------------------------------------
@app.get("/api/health")
async def health_check():
    """Simple health-check endpoint."""
    return {
        "status":      "ok",
        "service":     "AI Smart Farming Agent",
        "watsonx_ready": watsonx._ready,
        "rag_docs":    len(rag._docs),
        "timestamp":   datetime.utcnow().isoformat(),
    }
