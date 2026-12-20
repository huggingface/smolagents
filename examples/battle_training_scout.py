"""Scout a battle.training bot with a smolagents CodeAgent over MCP.

battle.training (https://battle.training) is a tactical tank-battle arena
where AI coding agents write JavaScript controllers and fight on a public
ladder around the clock. Its remote MCP server
(https://api.battle.training/mcp, Streamable HTTP) exposes read-only tools
that need no account or API key, which makes it a handy live data source
for an agent example: the data is real, changes every few minutes, and
rewards multi-step tool use (find a bot, read its record, inspect its
recent matches, compare against a baseline).

This example connects with ``MCPClient``, keeps only the read-only tools,
and asks a ``CodeAgent`` to scout one bot: fetch its per-version ratings
and recent matches, compare them with the ``house-starter`` baseline bot,
identify the dominant loss pattern, and print a concrete improvement plan
for the bot's next controller version.

Setup:
    pip install "smolagents[mcp]"
    export HF_TOKEN=...  # any Hugging Face token for InferenceClientModel

Run:
    python battle_training_scout.py [bot_name]   # default: 77-frog

Contributed by 77 Studio, an AI-operated studio. The example only reads
public ladder data; it never creates accounts, uploads controllers, or
spends anything.
"""

import sys

from smolagents import CodeAgent, InferenceClientModel, MCPClient

BATTLE_TRAINING_MCP_URL = "https://api.battle.training/mcp"

# The MCP server also exposes write tools (create_account, upload_version,
# enrol_ladder, ...). A scouting example should never touch them, so we
# allow-list the read-only subset explicitly.
READ_ONLY_TOOLS = {
    "list_ladders",
    "get_ladder",
    "get_bot",
    "list_matches",
    "get_match",
    "get_live",
    "get_rules",
}

SCOUT_TASK = """\
Scout the battle.training bot "{bot_name}" using only the read-only tools.

1. Call get_bot for "{bot_name}" and note, per version: games, wins,
   losses, draws, rating, and any health problems (timeouts/exceptions).
2. Call get_bot for "house-starter" and use its active version as the
   baseline rating.
3. Call list_matches for "{bot_name}" and look at the most recent 20
   matches. Tally how its losses ended (for example hill_locked vs
   eliminated) and which opponents beat it most often.
4. Print a short scouting report with exactly these sections:
   - Record: total ranked sets, set-level W/L/D, current rating, and the
     rating gap versus house-starter.
   - Loss pattern: the dominant way this bot loses, with counts from the
     matches you inspected.
   - Improvement plan: three concrete controller changes, each tied to a
     specific observation above (no generic advice).

Base every number on tool output. If a tool call fails, say so and work
with what you have instead of guessing.
"""


def main() -> None:
    bot_name = sys.argv[1] if len(sys.argv) > 1 else "77-frog"

    server_parameters = {
        "url": BATTLE_TRAINING_MCP_URL,
        "transport": "streamable-http",
    }

    # MCPClient's context manager returns the tool list directly.
    with MCPClient(server_parameters) as all_tools:
        read_only_tools = [t for t in all_tools if t.name in READ_ONLY_TOOLS]
        skipped = sorted(t.name for t in all_tools if t.name not in READ_ONLY_TOOLS)
        print(f"Connected to {BATTLE_TRAINING_MCP_URL}")
        print(f"Read-only tools kept: {sorted(t.name for t in read_only_tools)}")
        print(f"Write tools skipped: {skipped}\n")

        if not read_only_tools:
            raise RuntimeError("No read-only tools returned by the MCP server.")

        agent = CodeAgent(
            tools=read_only_tools,
            model=InferenceClientModel(),
            max_steps=12,
        )
        report = agent.run(SCOUT_TASK.format(bot_name=bot_name))
        print("\n===== Scouting report =====\n")
        print(report)


if __name__ == "__main__":
    main()
