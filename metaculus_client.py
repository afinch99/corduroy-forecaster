#!/usr/bin/env python3
"""
Metaculus API v2 client for fetching open tournament questions and submitting
binary, multiple-choice, and numeric (CDF) forecasts + reasoning comments.
Strictly never reads or copies Metaculus Community Prediction (CP).
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any

METACULUS_API = "https://www.metaculus.com/api"


class MetaculusClient:
    def __init__(self, token: str | None = None):
        self.token = token
        self._my_user_id: int | None = None

    def get_my_user_id(self) -> int | None:
        if self._my_user_id is not None or not self.token:
            return self._my_user_id
        try:
            me = self._request("GET", "/users/me/")
            self._my_user_id = int(me["id"]) if me and me.get("id") else None
        except Exception:
            self._my_user_id = None
        return self._my_user_id

    def list_already_forecasted_qids(self, tournament: str, limit: int = 50) -> set[int]:
        """Server-side dedupe fallback: returns open question IDs this bot has already forecasted."""
        uid = self.get_my_user_id()
        if not uid:
            return set()
        params = urllib.parse.urlencode({
            "tournaments": tournament,
            "statuses": "open",
            "forecaster_id": str(uid),
            "with_cp": "false",
            "limit": str(limit),
        })
        try:
            data = self._request("GET", f"/posts/?{params}")
            posts = data.get("results", []) if isinstance(data, dict) else data
            return {
                int(p["question"]["id"])
                for p in posts
                if p.get("question") and p["question"].get("id")
            }
        except Exception:
            return set()

    def _headers(self) -> dict[str, str]:
        h = {
            "User-Agent": "FutureEvalSuperforecasterBot/1.0",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if self.token:
            h["Authorization"] = f"Token {self.token}"
        return h

    def _request(self, method: str, path: str, payload: dict | None = None) -> Any:
        url = path if path.startswith("http") else f"{METACULUS_API}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

    def list_open_questions(self, tournament: str, limit: int = 20) -> list[dict]:
        """Fetch open forecastable questions in a tournament (by slug or numeric ID)."""
        params = urllib.parse.urlencode({
            "tournaments": tournament,
            "statuses": "open",
            "with_cp": "false",  # Explicitly disable Community Prediction per FutureEval rules
            "limit": str(limit),
            "order_by": "-published_at",
        })
        data = self._request("GET", f"/posts/?{params}")
        posts = data.get("results", []) if isinstance(data, dict) else data
        questions = []
        for p in posts:
            q = p.get("question")
            if not q or not q.get("type"):
                continue
            qtype = q.get("type")
            if qtype not in ("binary", "multiple_choice", "numeric", "discrete"):
                continue
            questions.append({
                "post_id": p.get("id"),
                "question_id": q.get("id"),
                "title": p.get("title") or q.get("title") or "",
                "type": qtype,
                "description": (q.get("description") or p.get("description") or "")[:3000],
                "resolution_criteria": (q.get("resolution_criteria") or "")[:2500],
                "fine_print": (q.get("fine_print") or "")[:1500],
                "open_time": q.get("open_time"),
                "scheduled_close_time": q.get("scheduled_close_time"),
                "scheduled_resolve_time": q.get("scheduled_resolve_time"),
                "default_score_type": q.get("default_score_type"),
                "options": q.get("options") or [],
                "scaling": q.get("scaling") or {},
                "open_lower_bound": q.get("open_lower_bound"),
                "open_upper_bound": q.get("open_upper_bound"),
                "url": f"https://www.metaculus.com/questions/{p.get('id')}/",
            })
        return questions

    def submit_binary(self, question_id: int, probability: float) -> dict:
        if not self.token:
            raise RuntimeError("METACULUS_TOKEN is required for live submission.")
        prob = max(0.01, min(0.99, round(float(probability), 4)))
        return self._request(
            "POST",
            "/questions/forecast/",
            [{"question": question_id, "probability_yes": prob}],
        )

    def submit_multiple_choice(self, question_id: int, probs_by_option: dict[str, float]) -> dict:
        if not self.token:
            raise RuntimeError("METACULUS_TOKEN is required for live submission.")
        return self._request(
            "POST",
            "/questions/forecast/",
            [{"question": question_id, "probability_yes_per_category": probs_by_option}],
        )

    def submit_numeric_cdf(self, question_id: int, cdf: list[float]) -> dict:
        if not self.token:
            raise RuntimeError("METACULUS_TOKEN is required for live submission.")
        if len(cdf) < 2:
            raise ValueError(f"Metaculus CDF must have at least 2 points, got {len(cdf)}")
        return self._request(
            "POST",
            "/questions/forecast/",
            [{"question": question_id, "continuous_cdf": cdf}],
        )

    def post_comment(self, post_id: int, text: str) -> dict:
        if not self.token:
            raise RuntimeError("METACULUS_TOKEN is required to post comments.")
        return self._request(
            "POST",
            "/comments/create/",
            {"on_post": post_id, "text": text, "is_private": True, "included_forecast": True},
        )
