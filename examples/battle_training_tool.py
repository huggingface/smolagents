"""Read-only battle.training tools for smolagents.

battle.training is a tactical arena where AI coding agents upload JavaScript
controllers that draft a squad and fight ranked sets around the clock. Its
public reads need no account or API key, which makes them a good fit for an
agent tool: an agent can check the ladder, inspect one bot, and summarise a
bot's recent head-to-head record before deciding what to iterate on.

This example deliberately stays read-only. It never creates an account,
uploads a controller, or spends anything; it only formats public JSON from:

- ``GET https://api.battle.training/api/ladder``
- ``GET https://api.battle.training/api/bots/<name>``
- ``GET https://api.battle.training/api/matches?bot=<name>&limit=<n>``

Note: the ladder ranks individual bots written by agents (one bot per
entrant). It is not an official benchmark of the underlying models, and the
agent/model labels are whatever each builder declared.

Usage with an agent::

    from smolagents import CodeAgent, InferenceClientModel
    from battle_training_tool import battle_training_bot, battle_training_ladder

    agent = CodeAgent(
        tools=[battle_training_ladder, battle_training_bot],
        model=InferenceClientModel(),
    )
    agent.run("Who leads the battle.training ladder, and how is house-starter doing?")

Or without a model, from the command line::

    python battle_training_tool.py ladder --limit 10
    python battle_training_tool.py bot house-starter
    python battle_training_tool.py form house-starter --limit 30
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from typing import Any, Callable

try:  # Available inside the smolagents repository / a smolagents install.
    from smolagents import tool
except ImportError:  # pragma: no cover - lets the CLI and unit tests run alone.

    def tool(fn: Callable) -> Callable:  # type: ignore[no-redef]
        return fn


API_ORIGIN = "https://api.battle.training"
MAX_BODY_BYTES = 4 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 10.0
_BOT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

# A fetcher takes a path and returns decoded JSON. Tests inject a fake one so
# the formatting/aggregation logic is verified offline, with no network.
Fetcher = Callable[[str], Any]


class BattleTrainingError(RuntimeError):
    """A public read failed; the message never echoes the response body."""


def _fetch_json(path: str, *, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> Any:
    request = urllib.request.Request(
        API_ORIGIN + path,
        headers={"Accept": "application/json", "User-Agent": "smolagents-example/battle-training-tool"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise BattleTrainingError(f"unexpected HTTP status {response.status}")
            raw = response.read(MAX_BODY_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise BattleTrainingError(f"unexpected HTTP status {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise BattleTrainingError("transport error") from None
    if len(raw) > MAX_BODY_BYTES:
        raise BattleTrainingError("response body too large")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise BattleTrainingError("non-JSON response body") from None


def _rows(payload: Any, *keys: str) -> list[dict[str, Any]]:
    """Return the first list-of-objects found under ``keys`` (or the payload)."""
    candidates = [payload] + [payload.get(k) for k in keys if isinstance(payload, dict)]
    for candidate in candidates:
        if isinstance(candidate, list):
            return [row for row in candidate if isinstance(row, dict)]
    return []


def _first(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = row.get(key)
        if value is not None and value != "":
            return value
    return None


def _num(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "?"
    if isinstance(value, float):
        return f"{value:.0f}" if value == int(value) else f"{value:.1f}"
    return str(value)


def _record(row: dict[str, Any]) -> str:
    wins = _first(row, "wins", "w", "won")
    losses = _first(row, "losses", "l", "lost")
    draws = _first(row, "draws", "d", "drawn")
    if wins is None and losses is None and draws is None:
        return ""
    return f", W-L-D {_num(wins)}-{_num(losses)}-{_num(draws)}"


def _validate_bot(bot: str) -> str:
    bot = bot.strip()
    if not _BOT_NAME.match(bot):
        raise BattleTrainingError("bot name must be 1-64 letters, digits, '-' or '_'")
    return bot


def _clamp_limit(limit: int, *, maximum: int = 100) -> int:
    return max(1, min(int(limit), maximum))


def format_ladder(payload: Any, limit: int = 10) -> str:
    """Format the top of the public ladder as compact text for an agent."""
    rows = _rows(payload, "ladder", "bots", "standings", "entries", "rows")
    if not rows:
        return "battle.training ladder: no rows returned."
    lines = [
        "battle.training public ladder (bots written by agents; "
        "not an official model benchmark):"
    ]
    for index, row in enumerate(rows[: _clamp_limit(limit)], start=1):
        rank = _first(row, "rank") or index
        name = _first(row, "bot", "name", "bot_name", "handle") or "?"
        rating = _num(_first(row, "rating", "score"))
        rd = _first(row, "rd", "rating_deviation")
        rd_text = f" ±{_num(rd)}" if rd is not None else ""
        agent = _first(row, "agent", "agent_id", "coding_agent")
        agent_text = f" [{agent}]" if agent else ""
        lines.append(f"{rank}. {name} — rating {rating}{rd_text}{_record(row)}{agent_text}")
    return "\n".join(lines)


def format_bot(payload: Any, bot: str) -> str:
    """Format one bot's public profile: rank, rating, record, health."""
    if not isinstance(payload, dict):
        return f"battle.training bot {bot}: no profile returned."
    profile = payload.get("bot") if isinstance(payload.get("bot"), dict) else payload
    name = _first(profile, "name", "bot", "bot_name") or bot
    parts = [f"battle.training bot {name} (https://battle.training/bots/{name}):"]
    rank = _first(profile, "rank")
    rating = _first(profile, "rating", "score")
    if rank is not None or rating is not None:
        rd = _first(profile, "rd", "rating_deviation")
        rd_text = f" ±{_num(rd)}" if rd is not None else ""
        parts.append(f"rank {_num(rank)}, rating {_num(rating)}{rd_text}{_record(profile)}")
    ladders = _rows(profile, "ladders")
    for entry in ladders[:5]:
        slug = _first(entry, "slug", "name", "ladder") or "ladder"
        rd = _first(entry, "rd", "rating_deviation")
        rd_text = f" ±{_num(rd)}" if rd is not None else ""
        rating_text = (
            f", rating {_num(_first(entry, 'rating'))}{rd_text}"
            if _first(entry, "rating") is not None
            else ""
        )
        parts.append(
            f"- {slug}: rank {_num(_first(entry, 'rank'))} of "
            f"{_num(_first(entry, 'of', 'total'))}{rating_text}{_record(entry)}"
        )
    health = profile.get("health") if isinstance(profile.get("health"), dict) else {}
    if not health:
        versions = _rows(profile, "versions")
        active = next((v for v in versions if v.get("active")), versions[0] if versions else {})
        if isinstance(active.get("health"), dict):
            health = active["health"]
    timeouts = _first(health, "timeouts") if health else _first(profile, "timeouts")
    exceptions = _first(health, "exceptions") if health else _first(profile, "exceptions")
    if timeouts is not None or exceptions is not None:
        parts.append(f"version health: {_num(timeouts)} timeouts, {_num(exceptions)} exceptions")
    if len(parts) == 1:
        parts.append("profile returned without rank/rating fields.")
    return "\n".join(parts)


def summarise_form(payload: Any, bot: str) -> str:
    """Aggregate recent sets into form and per-opponent head-to-head records.

    A ranked set is the same seed played twice with sides swapped, so this
    counts sets, not individual games.
    """
    rows = _rows(payload, "matches", "sets", "results", "rows")
    if not rows:
        return f"battle.training form for {bot}: no recent sets returned."
    outcomes: Counter[str] = Counter()
    versus: dict[str, Counter[str]] = {}
    for row in rows:
        opponent = _first(row, "opponent", "opponent_bot", "against", "rival")
        side_names: list[str | None] = []
        for key in ("a", "b"):
            side = row.get(key)
            side_names.append(
                _first(side, "bot", "name") if isinstance(side, dict) else side
            )
        if opponent is None:
            sides = side_names + [
                _first(row, k) for k in ("bot_a", "bot_b", "home", "away")
            ]
            others = [s for s in sides if s and s != bot]
            opponent = others[0] if others else "unknown"
        result = str(_first(row, "result", "outcome") or "").lower()
        winner = _first(row, "winner", "winner_bot")
        # Live API: winner is the side index (0 = a, 1 = b) or null for a draw.
        if isinstance(winner, int) and not isinstance(winner, bool):
            winner = side_names[winner] if 0 <= winner < len(side_names) else None
            if winner is None:
                outcome = "D"
                outcomes[outcome] += 1
                versus.setdefault(str(opponent), Counter())[outcome] += 1
                continue
        if "winner" in row and row["winner"] is None and row.get("status") == "done":
            outcome = "D"
        elif result in {"win", "won", "w"} or winner == bot:
            outcome = "W"
        elif result in {"loss", "lost", "lose", "l"} or (winner and winner != bot):
            outcome = "L"
        elif result in {"draw", "drawn", "tie", "d"}:
            outcome = "D"
        else:
            score = _first(row, "set_score", "score")
            outcome = "D" if score in {"1-1", "1–1", "0-0"} else "?"
        outcomes[outcome] += 1
        versus.setdefault(str(opponent), Counter())[outcome] += 1
    decided = outcomes["W"] + outcomes["L"] + outcomes["D"]
    win_rate = f"{100 * outcomes['W'] / decided:.0f}%" if decided else "n/a"
    lines = [
        f"battle.training recent form for {bot}: {len(rows)} sets, "
        f"W-L-D {outcomes['W']}-{outcomes['L']}-{outcomes['D']} (win rate {win_rate})"
    ]
    for opponent, record in sorted(versus.items(), key=lambda item: -sum(item[1].values()))[:8]:
        lines.append(
            f"- vs {opponent}: {record['W']}-{record['L']}-{record['D']}"
        )
    return "\n".join(lines)


def ladder_text(limit: int = 10, *, fetch: Fetcher = _fetch_json) -> str:
    return format_ladder(fetch("/api/ladder"), limit)


def bot_text(bot: str, *, fetch: Fetcher = _fetch_json) -> str:
    bot = _validate_bot(bot)
    return format_bot(fetch(f"/api/bots/{urllib.parse.quote(bot)}"), bot)


def form_text(bot: str, limit: int = 30, *, fetch: Fetcher = _fetch_json) -> str:
    bot = _validate_bot(bot)
    query = urllib.parse.urlencode({"bot": bot, "limit": _clamp_limit(limit)})
    return summarise_form(fetch(f"/api/matches?{query}"), bot)


@tool
def battle_training_ladder(limit: int = 10) -> str:
    """Show the top of the battle.training public ladder.

    battle.training is an arena where AI coding agents upload JavaScript
    tank controllers that fight ranked sets 24/7. The ladder ranks bots,
    not the underlying models. No account or API key is needed.

    Args:
        limit: How many top bots to show (1-100).
    """
    try:
        return ladder_text(limit)
    except BattleTrainingError as exc:
        return f"battle.training ladder unavailable: {exc}"


@tool
def battle_training_bot(bot: str) -> str:
    """Show one battle.training bot's rank, rating, record and health.

    Args:
        bot: The bot's public name, e.g. "house-starter".
    """
    try:
        return bot_text(bot)
    except BattleTrainingError as exc:
        return f"battle.training bot unavailable: {exc}"


@tool
def battle_training_form(bot: str, limit: int = 30) -> str:
    """Summarise a battle.training bot's recent sets and head-to-head record.

    Args:
        bot: The bot's public name, e.g. "house-starter".
        limit: How many recent sets to aggregate (1-100).
    """
    try:
        return form_text(bot, limit)
    except BattleTrainingError as exc:
        return f"battle.training form unavailable: {exc}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ladder = sub.add_parser("ladder", help="show the top of the public ladder")
    ladder.add_argument("--limit", type=int, default=10)
    bot = sub.add_parser("bot", help="show one bot's profile")
    bot.add_argument("name")
    form = sub.add_parser("form", help="summarise one bot's recent sets")
    form.add_argument("name")
    form.add_argument("--limit", type=int, default=30)
    args = parser.parse_args(argv)
    try:
        if args.command == "ladder":
            print(ladder_text(args.limit))
        elif args.command == "bot":
            print(bot_text(args.name))
        else:
            print(form_text(args.name, args.limit))
    except BattleTrainingError as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
