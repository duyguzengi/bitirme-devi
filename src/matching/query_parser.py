"""Natural language Turkish/English query parser for person & bag attribute extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from src.config import (
    HAIR_LENGTH_ALIASES,
    HAT_NEGATIVE_TOKENS,
    HAT_TOKENS,
    LOWER_TYPE_ALIASES,
    SHOE_TOKENS,
    SLEEVE_ALIASES,
    AGE_ALIASES,
    BAG_ALIASES,
    COLOR_ALIASES,
    GENDER_ALIASES,
    HAIR_ALIASES,
    LOWER_GARMENT_TOKENS,
    UPPER_GARMENT_TOKENS,
)


_TR_TRANSLATION = str.maketrans(
    {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "İ": "i",
        "I": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
    }
)


def normalize_turkish(text: str) -> str:
    """Normalize Turkish characters and punctuation for robust keyword matching."""
    cleaned = text.translate(_TR_TRANSLATION).lower()
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


@dataclass
class SearchQuery:
    """Structured multi-attribute query extracted from natural language."""

    raw_text: str
    bag_type: Optional[str] = None
    bag_color: Optional[str] = None
    upper_color: Optional[str] = None
    lower_color: Optional[str] = None
    general_colors: List[str] = field(default_factory=list)
    gender: Optional[str] = None
    age_group: Optional[str] = None
    hair_tone: Optional[str] = None
    lower_type: Optional[str] = None      # pants / shorts / skirt
    sleeve: Optional[str] = None          # short / long
    hair_length: Optional[str] = None     # short / long
    hat: Optional[bool] = None            # True: sapkali, False: sapkasiz
    hat_color: Optional[str] = None
    shoe_color: Optional[str] = None

    def has_structured_constraints(self) -> bool:
        return any(
            [
                self.lower_type,
                self.sleeve,
                self.hair_length,
                self.hat is not None,
                self.hat_color,
                self.shoe_color,
                self.bag_type,
                self.bag_color,
                self.upper_color,
                self.lower_color,
                self.general_colors,
                self.gender,
                self.age_group,
                self.hair_tone,
            ]
        )


def _match_color_token(token: str) -> Optional[str]:
    for canonical, aliases in COLOR_ALIASES.items():
        for alias in aliases:
            norm_alias = normalize_turkish(alias)
            if token == norm_alias or token.startswith(norm_alias):
                return canonical
    return None


def _match_role_token(token: str, next_token: str = "") -> Optional[str]:
    pair = f"{token} {next_token}".strip()
    for bag_cls in ("backpack", "handbag", "suitcase", "any"):
        for alias in BAG_ALIASES[bag_cls]:
            norm_alias = normalize_turkish(alias)
            if " " in norm_alias and pair == norm_alias:
                return f"bag:{bag_cls}"
            if " " not in norm_alias and (token == norm_alias or token.startswith(norm_alias)):
                return f"bag:{bag_cls}"

    for h_tok in HAT_TOKENS:
        norm_h = normalize_turkish(h_tok)
        if token == norm_h or (len(norm_h) >= 4 and token.startswith(norm_h)):
            return "hat"

    for s_tok in SHOE_TOKENS:
        norm_s = normalize_turkish(s_tok)
        if token == norm_s or (len(norm_s) >= 4 and token.startswith(norm_s)):
            return "shoes"

    for u_tok in UPPER_GARMENT_TOKENS:
        norm_u = normalize_turkish(u_tok)
        if token == norm_u or token.startswith(norm_u):
            return "upper"

    for l_tok in LOWER_GARMENT_TOKENS:
        norm_l = normalize_turkish(l_tok)
        if token == norm_l or token.startswith(norm_l):
            return "lower"

    return None


# Kokten sonra gelebilecek Turkce ekler (normalize edilmis: i/u/o/s/c/g sade).
# Yalniz on-ek kontrolu yetmez: "beyaz" kelimesi "bey" (erkek) ile baslar ama "-az" ek degildir.
_SUFFIXES = (
    "", "li", "lu", "ler", "lar", "leri", "lari", "i", "u", "e", "a", "in", "un", "nin", "nun",
    "de", "da", "den", "dan", "te", "ta", "ten", "tan", "yi", "yu", "ye", "ya", "si", "su",
    "lik", "luk", "cik", "cuk", "ce", "ca", "imiz", "iniz", "im", "um", "lari", "leri",
)
_NEGATIONS = ("siz", "suz")  # "eteksiz", "sapkasiz": ozellik YOK demektir


def _alias_matches(token: str, alias: str) -> bool:
    """token == alias + (Turkce ek). Olumsuzluk ekleri (siz/suz) eslesme sayilmaz."""
    if not token.startswith(alias):
        return False
    rest = token[len(alias):]
    if any(rest.startswith(n) for n in _NEGATIONS):
        return False
    return rest in _SUFFIXES or (len(alias) >= 5 and len(rest) <= 4)  # uzun kokte serbest kisa ek


def _match_alias_group(text_norm: str, tokens: List[str], alias_map: dict) -> Optional[str]:
    for canonical, aliases in alias_map.items():
        for alias in aliases:
            na = normalize_turkish(alias)
            if " " in na and na in text_norm:
                return canonical
            if " " not in na and any(_alias_matches(t, na) for t in tokens):
                return canonical
    return None


def parse_search_query(text: str) -> SearchQuery:
    """Parse free-form Turkish/English person descriptions into attribute targets.

    Examples:
    - "kırmızı sırt çantalı siyah ceketli kişi"
      -> bag_type='backpack', bag_color='red', upper_color='black'
    - "kırmızı tişörtlü sarışın genç kadın"
      -> upper_color='red', hair_tone='blonde', age_group='young', gender='female'
    """
    norm = normalize_turkish(text)
    query = SearchQuery(raw_text=text.strip())
    if not norm:
        return query

    all_tokens = norm.split()
    query.gender = _match_alias_group(norm, all_tokens, GENDER_ALIASES)
    query.age_group = _match_alias_group(norm, all_tokens, AGE_ALIASES)
    query.hair_tone = _match_alias_group(norm, all_tokens, HAIR_ALIASES)
    query.lower_type = _match_alias_group(norm, all_tokens, LOWER_TYPE_ALIASES)
    query.sleeve = _match_alias_group(norm, all_tokens, SLEEVE_ALIASES)
    query.hair_length = _match_alias_group(norm, all_tokens, HAIR_LENGTH_ALIASES)
    neg_hat = [normalize_turkish(t) for t in HAT_NEGATIVE_TOKENS]
    pos_hat = [normalize_turkish(t) for t in HAT_TOKENS]
    if any(t.startswith(n) for t in all_tokens for n in neg_hat):
        query.hat = False
    elif any(t == p or (len(p) >= 4 and t.startswith(p)) for t in all_tokens for p in pos_hat):
        query.hat = True

    # Split into sub-clauses so adjacent attributes don't bleed across commas/conjunctions
    clauses = re.split(r"\b(?:ve|ile|and)\b|[,;+]", text.lower())
    for raw_clause in clauses:
        clause_norm = normalize_turkish(raw_clause)
        if not clause_norm:
            continue
        tokens = clause_norm.split()

        clause_colors: List[Tuple[int, str]] = []
        clause_roles: List[Tuple[int, str]] = []

        i = 0
        while i < len(tokens):
            tok = tokens[i]
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            role = _match_role_token(tok, nxt)
            if role:
                clause_roles.append((i, role))
                if role.startswith("bag:"):
                    bag_kind = role.split(":", 1)[1]
                    if query.bag_type is None or query.bag_type == "any":
                        query.bag_type = bag_kind
                if nxt and any(normalize_turkish(a) == f"{tok} {nxt}" for vals in BAG_ALIASES.values() for a in vals):
                    i += 2
                    continue
            else:
                col = _match_color_token(tok)
                if col:
                    clause_colors.append((i, col))
            i += 1

        for c_idx, color in clause_colors:
            # Bind each color to the nearest role in the clause (favoring right-hand noun in Turkish/English)
            best_role = None
            best_dist = 999
            for r_idx, role in clause_roles:
                dist = abs(r_idx - c_idx)
                # Slight preference for nouns following the adjective (e.g. "kırmızı çanta")
                weighted_dist = dist - (0.25 if r_idx > c_idx else 0.0)
                if weighted_dist < best_dist:
                    best_dist = weighted_dist
                    best_role = role

            if best_role and best_dist <= 3.5:
                if best_role.startswith("bag:") and query.bag_color is None:
                    query.bag_color = color
                elif best_role == "upper" and query.upper_color is None:
                    query.upper_color = color
                elif best_role == "lower" and query.lower_color is None:
                    query.lower_color = color
                elif best_role == "hat" and query.hat_color is None:
                    query.hat_color = color
                elif best_role == "shoes" and query.shoe_color is None:
                    query.shoe_color = color
            else:
                if color not in query.general_colors:
                    query.general_colors.append(color)

    return query
