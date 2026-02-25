"""
LLm_explainer.py
================
Generates natural-language explanations of cloudburst risk predictions.

Priority chain:
  1. Google Gemini API  (if GEMINI_API_KEY env var is set)
  2. OpenAI ChatGPT API (if OPENAI_API_KEY env var is set)
  3. Built-in rule-based explainer (always works, no API key needed)

Usage:
    from inference.LLm_explainer import explain_prediction

    text = explain_prediction(
        probability=0.72,
        temp_kelvin=308.5,
        precip_meters=0.0045,
        city="Mumbai",
        state="Maharashtra",
    )
    print(text)
"""

import os

# ─────────────────────────────────────────────────────────────────
# PROMPT TEMPLATE
# ─────────────────────────────────────────────────────────────────
def _build_prompt(probability: float, temp_kelvin: float,
                  precip_meters: float, city: str | None,
                  state: str | None) -> str:
    pct       = round(probability * 100, 1)
    temp_c    = round(temp_kelvin - 273.15, 1)
    precip_mm = round(precip_meters * 1000, 3)
    level     = "HIGH" if probability >= 0.66 else "MODERATE" if probability >= 0.33 else "LOW"
    location  = f"{city}, {state}" if city and state else (city or "the monitored region")

    return f"""You are a meteorologist explaining cloudburst risk predictions to an emergency management team.

A hybrid CNN+FNN deep learning model (trained on MOSDAC satellite imagery and ERA5 meteorological data)
has just produced a prediction for {location}:

- Cloudburst risk probability: {pct}% ({level} RISK)
- 2-metre temperature: {temp_c}°C ({temp_kelvin} K)
- Total precipitation: {precip_mm} mm ({precip_meters} m)
- Model threshold: 50% (above = RISK, below = NO RISK)

Write a clear, concise 3-4 sentence explanation that:
1. States the risk level and probability in plain English
2. Explains what the temperature and precipitation values suggest about atmospheric conditions
3. Gives a brief recommendation for emergency managers or citizens
4. Uses professional but accessible language (no jargon)

Do NOT include bullet points — write flowing prose only.
"""


# ─────────────────────────────────────────────────────────────────
# GEMINI EXPLAINER
# ─────────────────────────────────────────────────────────────────
def _explain_gemini(prompt: str) -> str:
    import google.generativeai as genai
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.0-flash-lite")
    response = model.generate_content(prompt)
    return response.text.strip()


# ─────────────────────────────────────────────────────────────────
# OPENAI EXPLAINER
# ─────────────────────────────────────────────────────────────────
def _explain_openai(prompt: str) -> str:
    from openai import OpenAI
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set")
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=280,
        temperature=0.6,
    )
    return response.choices[0].message.content.strip()


# ─────────────────────────────────────────────────────────────────
# RULE-BASED FALLBACK (no API key required)
# ─────────────────────────────────────────────────────────────────
def _explain_rule_based(probability: float, temp_kelvin: float,
                        precip_meters: float, city: str | None,
                        state: str | None) -> str:
    pct       = round(probability * 100, 1)
    temp_c    = round(temp_kelvin - 273.15, 1)
    precip_mm = round(precip_meters * 1000, 3)
    location  = f"{city}" if city else "the monitored region"

    # Risk interpretation
    if probability >= 0.66:
        risk_sentence = (
            f"The model has detected a HIGH cloudburst risk of {pct}% for {location}, "
            f"indicating that atmospheric conditions are highly favourable for a sudden, intense rainfall event."
        )
        action = (
            "Emergency managers should issue immediate advisories, activate flood-response protocols, "
            "and alert citizens in low-lying and flood-prone areas."
        )
    elif probability >= 0.33:
        risk_sentence = (
            f"The model indicates a MODERATE cloudburst risk of {pct}% for {location}, "
            f"suggesting elevated but not yet critical atmospheric instability."
        )
        action = (
            "Authorities are advised to monitor conditions closely, keep drainage infrastructure clear, "
            "and be ready to escalate warnings if precipitation increases further."
        )
    else:
        risk_sentence = (
            f"Current conditions show a LOW cloudburst risk of {pct}% for {location}, "
            f"and the model does not anticipate significant convective activity at this time."
        )
        action = (
            "Routine monitoring is sufficient for now; no immediate emergency action is required, "
            "though conditions should continue to be tracked as the weather evolves."
        )

    # Temperature interpretation
    if temp_c >= 38:
        temp_note = (
            f"The recorded surface temperature of {temp_c}°C is extremely high, "
            "indicating strong surface heating that can intensify convective updrafts."
        )
    elif temp_c >= 32:
        temp_note = (
            f"The surface temperature of {temp_c}°C is warm, providing sufficient energy "
            "to support moderate to heavy convective rainfall if moisture is present."
        )
    elif temp_c >= 25:
        temp_note = (
            f"Temperatures are at {temp_c}°C — moderately warm — and represent typical "
            "monsoon-season conditions where localised heavy rain is possible."
        )
    else:
        temp_note = (
            f"The temperature of {temp_c}°C is relatively cool, which generally limits "
            "surface-driven convection and reduces immediate cloudburst potential."
        )

    # Precipitation interpretation
    if precip_mm >= 5:
        precip_note = (
            f"Accumulated precipitation of {precip_mm} mm is substantial, suggesting active "
            "rainfall that may intensify rapidly over short timescales."
        )
    elif precip_mm >= 1:
        precip_note = (
            f"Precipitation stands at {precip_mm} mm — light but measurable moisture — "
            "which the model has factored into its risk assessment."
        )
    elif precip_mm > 0:
        precip_note = (
            f"Only trace precipitation ({precip_mm} mm) is recorded; the satellite imagery "
            "branch of the model is the primary driver of this estimate."
        )
    else:
        precip_note = (
            "No precipitation has been recorded in this period; the risk estimate is driven "
            "primarily by satellite-derived cloud-top temperature patterns."
        )

    return f"{risk_sentence} {temp_note} {precip_note} {action}"


# ─────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────
def explain_prediction(
    probability: float,
    temp_kelvin: float,
    precip_meters: float,
    city: str | None = None,
    state: str | None = None,
) -> dict:
    """
    Generate a natural-language explanation of a cloudburst prediction.

    Returns:
        {
            "explanation": str,     # The explanation text
            "source":      str,     # "gemini" | "openai" | "rule_based"
            "error":       str|None # Set if LLM failed but fallback succeeded
        }
    """
    prompt = _build_prompt(probability, temp_kelvin, precip_meters, city, state)
    error_msg = None

    # 1. Try Gemini
    if os.environ.get("GEMINI_API_KEY"):
        try:
            text = _explain_gemini(prompt)
            return {"explanation": text, "source": "gemini", "error": None}
        except Exception as e:
            error_msg = f"Gemini failed: {e}"

    # 2. Try OpenAI
    if os.environ.get("OPENAI_API_KEY"):
        try:
            text = _explain_openai(prompt)
            return {"explanation": text, "source": "openai", "error": None}
        except Exception as e:
            error_msg = f"OpenAI failed: {e}"

    # 3. Rule-based fallback (always works)
    text = _explain_rule_based(probability, temp_kelvin, precip_meters, city, state)
    return {"explanation": text, "source": "rule_based", "error": error_msg}
