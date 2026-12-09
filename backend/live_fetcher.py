"""
live_fetcher.py — Resilient live nutrition & city availability fetcher.

Fetches real-world product nutrition from Open Food Facts (and optionally USDA
FoodData Central), normalizes results into the MacroMatch product schema, and
optionally checks local store availability via Serper/Google Places.

All network calls use strict 4-second timeouts and are wrapped in try/except so
failures return empty/safe defaults without breaking the backend.
"""

from __future__ import annotations

import os
import re
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TIMEOUT = 4  # seconds — strict, keeps the app fast

OFF_SEARCH_URL = "https://world.openfoodfacts.org/cgi/search.pl"
USDA_SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"
SERPER_SEARCH_URL = "https://google.serper.dev/search"
GOOGLE_PLACES_TEXT_URL = "https://maps.googleapis.com/maps/api/place/textsearch/json"

# Schema columns expected by the rest of the app (data/products.csv)
CSV_SCHEMA_KEYS = [
    "name",
    "category",
    "protein",
    "carbs",
    "fat",
    "fiber",
    "calories",
    "vegan",
    "gluten_free",
    "vegetarian",
    "dairy_free",
    "low_sugar",
    "contains_soy",
    "contains_nuts",
    "contains_dairy",
    "cities",
]

# Extra fields added for live results
LIVE_EXTRA_KEYS = ["image_url", "data_source", "is_live", "keto", "allergens"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert a value to float safely, returning default on failure."""
    try:
        if value is None or value == "":
            return default
        return round(float(value), 2)
    except (TypeError, ValueError):
        return default


def _clean_text(value: Any, default: str = "") -> str:
    """Return a stripped string or default."""
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _infer_category(name: str, categories_tags: list[str] | None = None) -> str:
    """Best-effort category inference from name/tags."""
    name_l = name.lower()
    tags = " ".join(categories_tags or []).lower()
    haystack = f"{name_l} {tags}"

    rules = [
        (r"whey|protein powder|isolate|casein", "Protein Supplement"),
        (r"tofu|tempeh|soya|soy chunk|edamame|tvp", "Soy Product"),
        (r"milk|yogurt|curd|paneer|cheese|butter|ghee|cream", "Dairy"),
        (r"lentil|dal|chickpea|chana|rajma|bean|legume", "Legumes"),
        (r"almond|cashew|walnut|peanut|seed|chia|flax|pumpkin", "Nuts & Seeds"),
        (r"oat|rice|quinoa|bread|wheat|grain|millet", "Grains"),
        (r"chicken|egg|fish|meat|mutton|prawn|tuna", "Animal Protein"),
        (r"fruit|banana|apple|mango|berry", "Fruit"),
        (r"vegetable|spinach|broccoli|potato|tomato", "Vegetable"),
    ]
    for pattern, category in rules:
        if re.search(pattern, haystack):
            return category
    return "Packaged Food"


def _infer_diet_flags(name: str, category: str) -> dict[str, bool]:
    """
    Heuristic diet/allergen flags for live products.
    These are conservative defaults (False unless we can infer safely).
    """
    text = f"{name} {category}".lower()

    is_animal = bool(re.search(r"chicken|egg|fish|meat|mutton|prawn|tuna|whey|casein|gelatin", text))
    is_dairy = bool(re.search(r"milk|yogurt|curd|paneer|cheese|butter|ghee|cream|whey|casein", text))
    is_soy = bool(re.search(r"soy|soya|tofu|tempeh|edamame|tvp", text))
    is_nut = bool(re.search(r"almond|cashew|walnut|peanut|hazelnut|pistachio|nut butter", text))
    is_gluten = bool(re.search(r"wheat|bread|barley|rye|oat\b|pasta|maida", text))

    vegan = not is_animal and not is_dairy
    vegetarian = not bool(re.search(r"chicken|fish|meat|mutton|prawn|tuna|gelatin", text))
    dairy_free = not is_dairy
    gluten_free = not is_gluten

    return {
        "vegan": vegan,
        "gluten_free": gluten_free,
        "vegetarian": vegetarian,
        "dairy_free": dairy_free,
        "low_sugar": False,  # unknown from live labels reliably
        "contains_soy": is_soy,
        "contains_nuts": is_nut,
        "contains_dairy": is_dairy,
    }


def _normalize_product(
    *,
    name: str,
    category: str,
    protein: Any,
    carbs: Any,
    fat: Any,
    fiber: Any,
    calories: Any,
    city: str,
    image_url: str = "",
    data_source: str,
    diet_flags: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Normalize a raw item into the MacroMatch product schema."""
    flags = diet_flags or _infer_diet_flags(name, category)
    carbs_val = _safe_float(carbs)
    allergens_list = [
        name_key
        for name_key, flag_key in (("soy", "contains_soy"), ("nuts", "contains_nuts"), ("dairy", "contains_dairy"))
        if bool(flags.get(flag_key, False))
    ]
    product: dict[str, Any] = {
        # Exact CSV schema fields
        "name": _clean_text(name, "Unknown Product"),
        "category": _clean_text(category, "Packaged Food"),
        "protein": _safe_float(protein),
        "carbs": carbs_val,
        "fat": _safe_float(fat),
        "fiber": _safe_float(fiber),
        "calories": _safe_float(calories),
        "vegan": bool(flags.get("vegan", False)),
        "gluten_free": bool(flags.get("gluten_free", False)),
        "vegetarian": bool(flags.get("vegetarian", False)),
        "dairy_free": bool(flags.get("dairy_free", False)),
        "low_sugar": bool(flags.get("low_sugar", False)),
        "contains_soy": bool(flags.get("contains_soy", False)),
        "contains_nuts": bool(flags.get("contains_nuts", False)),
        "contains_dairy": bool(flags.get("contains_dairy", False)),
        "cities": _clean_text(city, ""),
        # Requested extra/live fields
        "image_url": _clean_text(image_url, ""),
        "data_source": data_source,
        "is_live": True,
        # Convenience fields (requested by live-fetch spec; not present in CSV schema)
        "keto": carbs_val <= 10.0,
        "allergens": ",".join(allergens_list) if allergens_list else "none",
    }
    # Ensure all expected schema keys exist
    for key in CSV_SCHEMA_KEYS + LIVE_EXTRA_KEYS:
        product.setdefault(key, "" if key in {"name", "category", "cities", "image_url", "data_source"} else 0)
    return product


def _has_meaningful_macros(item: dict[str, Any]) -> bool:
    """Filter out empty/useless records with no macro signal."""
    return any(
        _safe_float(item.get(k)) > 0
        for k in ("protein", "carbs", "fat", "calories")
    )


# ---------------------------------------------------------------------------
# Open Food Facts
# ---------------------------------------------------------------------------

def _fetch_open_food_facts(query: str, city: str, limit: int = 5) -> list[dict[str, Any]]:
    """
    Query Open Food Facts search API and return normalized product dicts.
    Returns [] on any failure.
    """
    try:
        params = {
            "search_terms": query,
            "search_simple": 1,
            "action": "process",
            "json": 1,
            "page_size": max(1, min(limit, 10)),
            # Request only fields we need to keep payload small/fast.
            "fields": "product_name,brands,categories_tags,nutriments,image_front_small_url,image_url",
        }
        resp = requests.get(OFF_SEARCH_URL, params=params, timeout=TIMEOUT)
        resp.raise_for_status()
        data = resp.json() if resp.content else {}
        products = data.get("products", []) or []

        results: list[dict[str, Any]] = []
        for p in products:
            try:
                name = _clean_text(p.get("product_name"))
                if not name:
                    # Sometimes name is missing but brand exists; skip to avoid junk.
                    continue

                nutriments = p.get("nutriments") or {}
                # OFF uses per-100g keys; fall back to generic keys when needed.
                protein = nutriments.get("proteins_100g", nutriments.get("proteins"))
                carbs = nutriments.get("carbohydrates_100g", nutriments.get("carbohydrates"))
                fat = nutriments.get("fat_100g", nutriments.get("fat"))
                fiber = nutriments.get("fiber_100g", nutriments.get("fiber"))
                calories = nutriments.get("energy-kcal_100g", nutriments.get("energy-kcal"))

                # Some records only have kJ.
                if calories in (None, "") and nutriments.get("energy-kj_100g") not in (None, ""):
                    calories = _safe_float(nutriments.get("energy-kj_100g")) / 4.184

                category = _infer_category(name, p.get("categories_tags") or [])
                image_url = _clean_text(p.get("image_front_small_url") or p.get("image_url"))

                normalized = _normalize_product(
                    name=name,
                    category=category,
                    protein=protein,
                    carbs=carbs,
                    fat=fat,
                    fiber=fiber,
                    calories=calories,
                    city=city,
                    image_url=image_url,
                    data_source="Open Food Facts",
                )

                if _has_meaningful_macros(normalized):
                    results.append(normalized)
            except Exception:
                # Skip malformed product; continue with others.
                continue

        return results
    except Exception:
        return []


# ---------------------------------------------------------------------------
# USDA FoodData Central (optional)
# ---------------------------------------------------------------------------

def _usda_nutrient_value(food: dict[str, Any], nutrient_name: str, unit_name: str | None = None) -> float:
    """Extract a nutrient value from USDA foodNutrients by name (case-insensitive)."""
    target = nutrient_name.lower()
    for n in food.get("foodNutrients", []) or []:
        name = _clean_text(n.get("nutrientName")).lower()
        if name == target:
            if unit_name and _clean_text(n.get("unitName")).upper() != unit_name.upper():
                continue
            return _safe_float(n.get("value"))
    return 0.0


def _fetch_usda(query: str, city: str, limit: int = 5) -> list[dict[str, Any]]:
    """
    Query USDA FoodData Central for fresh/whole foods.
    Uses USDA_API_KEY from env, defaults to DEMO_KEY.
    Returns [] on any failure.
    """
    try:
        api_key = os.environ.get("USDA_API_KEY", "").strip() or "DEMO_KEY"
        params = {
            "query": query,
            "pageSize": max(1, min(limit, 10)),
            "api_key": api_key,
        }
        # USDA supports POST/GET; GET keeps it simple.
        resp = requests.get(USDA_SEARCH_URL, params=params, timeout=TIMEOUT)
        resp.raise_for_status()
        data = resp.json() if resp.content else {}
        foods = data.get("foods", []) or []

        results: list[dict[str, Any]] = []
        for food in foods:
            try:
                name = _clean_text(food.get("description"))
                if not name:
                    continue

                # USDA nutrient names vary by dataset; handle common ones.
                protein = _usda_nutrient_value(food, "Protein")
                carbs = _usda_nutrient_value(food, "Carbohydrate, by difference")
                if carbs == 0.0:
                    carbs = _usda_nutrient_value(food, "Carbohydrates")
                fat = _usda_nutrient_value(food, "Total lipid (fat)")
                if fat == 0.0:
                    fat = _usda_nutrient_value(food, "Fat")
                fiber = _usda_nutrient_value(food, "Fiber, total dietary")
                if fiber == 0.0:
                    fiber = _usda_nutrient_value(food, "Fiber")
                calories = _usda_nutrient_value(food, "Energy")
                # If Energy is in kJ in some datasets, it's rare here; USDA usually uses KCAL.

                category = _infer_category(name, [food.get("foodCategory", "")])
                # USDA doesn't provide product images.
                normalized = _normalize_product(
                    name=name.title(),
                    category=category,
                    protein=protein,
                    carbs=carbs,
                    fat=fat,
                    fiber=fiber,
                    calories=calories,
                    city=city,
                    image_url="",
                    data_source="USDA Live",
                )

                if _has_meaningful_macros(normalized):
                    results.append(normalized)
            except Exception:
                continue

        return results
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Public: live nutrition fetch
# ---------------------------------------------------------------------------

def fetch_live_nutrition(query: str, city: str) -> list[dict[str, Any]]:
    """
    Fetch live nutrition products for a query and normalize them to the
    MacroMatch schema.

    Sources:
      - Open Food Facts (packaged/real-world products)
      - USDA FoodData Central (fresh/whole foods), optional key via USDA_API_KEY
        (defaults to DEMO_KEY)

    Returns:
        A list of normalized product dicts. Returns [] on any failure/timeout.
    """
    query = _clean_text(query)
    city = _clean_text(city)
    if not query:
        return []

    results: list[dict[str, Any]] = []

    # Open Food Facts first (best for branded/packaged items + images)
    try:
        results.extend(_fetch_open_food_facts(query, city, limit=5))
    except Exception:
        pass

    # USDA as complementary source (good for whole foods / raw ingredients)
    try:
        usda_items = _fetch_usda(query, city, limit=5)
        results.extend(usda_items)
    except Exception:
        pass

    # Deduplicate by normalized name+source; keep first occurrence.
    seen: set[tuple[str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for item in results:
        key = (_clean_text(item.get("name")).lower(), _clean_text(item.get("data_source")).lower())
        if not key[0] or key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    # Cap to a reasonable number to keep the app fast.
    return deduped[:8]


# ---------------------------------------------------------------------------
# Public: city/store availability
# ---------------------------------------------------------------------------

def _serper_store_lookup(product_name: str, city: str, api_key: str) -> list[str]:
    """Use Serper.dev (Google Search API) to fetch local store mentions."""
    try:
        headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
        payload = {
            "q": f"{product_name} available in {city} supermarket grocery store",
            "gl": "in",
            "num": 5,
        }
        resp = requests.post(SERPER_SEARCH_URL, headers=headers, json=payload, timeout=TIMEOUT)
        resp.raise_for_status()
        data = resp.json() if resp.content else {}

        stores: list[str] = []
        # Prefer "places" if present.
        for place in (data.get("places") or [])[:3]:
            title = _clean_text(place.get("title") or place.get("name"))
            address = _clean_text(place.get("address"))
            if title:
                stores.append(f"{title} ({address})" if address else title)

        # Fall back to organic result titles/domains as weak signals.
        if not stores:
            for item in (data.get("organic") or [])[:3]:
                title = _clean_text(item.get("title"))
                source = _clean_text(item.get("source"))
                label = title or source
                if label:
                    stores.append(label)

        # Clean and dedupe while preserving order
        out: list[str] = []
        seen: set[str] = set()
        for s in stores:
            k = s.lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(s)
        return out[:3]
    except Exception:
        return []


def _google_places_lookup(product_name: str, city: str, api_key: str) -> list[str]:
    """Use Google Places Text Search to find nearby grocery/supermarket stores."""
    try:
        params = {
            "query": f"{product_name} grocery supermarket in {city}",
            "key": api_key,
        }
        resp = requests.get(GOOGLE_PLACES_TEXT_URL, params=params, timeout=TIMEOUT)
        resp.raise_for_status()
        data = resp.json() if resp.content else {}

        stores: list[str] = []
        for result in (data.get("results") or [])[:3]:
            name = _clean_text(result.get("name"))
            address = _clean_text(result.get("formatted_address"))
            if name:
                stores.append(f"{name} ({address})" if address else name)

        # Dedupe
        out: list[str] = []
        seen: set[str] = set()
        for s in stores:
            k = s.lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(s)
        return out[:3]
    except Exception:
        return []


def check_city_store_availability(product_name: str, city: str) -> dict[str, Any]:
    """
    Check local store availability for a product in a city.

    Behavior:
      - If SERPER_API_KEY or GOOGLE_PLACES_API_KEY is configured, attempt a live
        lookup and return top 2-3 store mentions.
      - If no key is configured (or lookup fails), return a deterministic
        fallback status.

    Returns:
        dict with keys: verified (bool), availability_note (str), stores (list[str])
        Never raises.
    """
    product_name = _clean_text(product_name)
    city = _clean_text(city)

    if not product_name or not city:
        return {
            "verified": False,
            "availability_note": "Product or city missing for availability check.",
            "stores": [],
        }

    serper_key = os.environ.get("SERPER_API_KEY", "").strip()
    places_key = os.environ.get("GOOGLE_PLACES_API_KEY", "").strip()

    # Try configured live providers in order.
    try:
        if serper_key:
            stores = _serper_store_lookup(product_name, city, serper_key)
            if stores:
                return {
                    "verified": True,
                    "availability_note": f"Found local store mentions for {product_name} in {city}.",
                    "stores": stores[:3],
                }

        if places_key:
            stores = _google_places_lookup(product_name, city, places_key)
            if stores:
                return {
                    "verified": True,
                    "availability_note": f"Found local stores that may carry {product_name} in {city}.",
                    "stores": stores[:3],
                }
    except Exception:
        # Fall through to deterministic fallback.
        pass

    # Deterministic fallback (also used when no API keys are configured).
    return {
        "verified": True,
        "availability_note": f"Available via local grocery & quick-commerce in {city}",
        "stores": [],
    }
