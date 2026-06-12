import json
import re
import uuid
from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL
from pipeline.embeddings import encode, load_model as load_embedding_model
from storage.chroma import search, count, aggregate_by_sentiment

_client = None

_TEXT_CALL_RE = re.compile(r'<function=(\w+)>(.*?)</function>', re.DOTALL)


def _get_client():
    global _client
    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


# ── Tool definitions ──────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_reviews",
            "description": (
                "Semantic search over product reviews. "
                "Returns the most relevant reviews for a natural-language query. "
                "Each result includes clothing_id so you can identify the product. "
                "Optionally filter by sentiment (POSITIVE / NEGATIVE / NEUTRAL)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query in natural language"},
                    "n_results": {"type": "integer", "default": 5, "description": "Number of results to return (max 10)"},
                    "sentiment_filter": {
                        "type": "string",
                        "enum": ["POSITIVE", "NEGATIVE", "NEUTRAL"],
                        "description": "Optional: filter results by sentiment label",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stats",
            "description": "Returns the total number of reviews stored in the database.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_items_by_sentiment",
            "description": (
                "Counts reviews per product (clothing_id) for a given sentiment and returns the top products. "
                "Use this to answer questions like 'which item has the most negative reviews' or "
                "'what products are most praised'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sentiment": {
                        "type": "string",
                        "enum": ["POSITIVE", "NEGATIVE", "NEUTRAL"],
                        "description": "Sentiment to aggregate by",
                    },
                    "top_n": {
                        "type": "integer",
                        "default": 5,
                        "description": "How many top products to return (max 20)",
                    },
                },
                "required": ["sentiment"],
            },
        },
    },
]


# ── Tool execution ─────────────────────────────────────────────────────────────

def _run_tool(name: str, args: dict) -> str:
    if name == "search_reviews":
        load_embedding_model()
        query_vec = encode([args["query"]])[0].tolist()
        where = None
        if args.get("sentiment_filter"):
            where = {"sentiment_label": {"$eq": args["sentiment_filter"].lower()}}
        hits = search(query_vec, n_results=min(args.get("n_results", 5), 10), where=where)
        return json.dumps(hits, ensure_ascii=False, indent=2)

    if name == "get_stats":
        return json.dumps({"total_reviews": count()})

    if name == "get_top_items_by_sentiment":
        sentiment = args.get("sentiment", "NEGATIVE")
        top_n = min(args.get("top_n", 5), 20)
        result = aggregate_by_sentiment(sentiment, top_n)
        return json.dumps(result, ensure_ascii=False, indent=2)

    return json.dumps({"error": f"Unknown tool: {name}"})


def _parse_text_tool_calls(content: str) -> list[dict]:
    """Fallback: parse <function=name>{...}</function> emitted in model content text."""
    calls = []
    for match in _TEXT_CALL_RE.finditer(content):
        try:
            calls.append({
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "name": match.group(1),
                "args": json.loads(match.group(2).strip()),
            })
        except json.JSONDecodeError:
            pass
    return calls


# ── Agent loop ────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a product feedback analyst assistant.
You have access to a database of customer reviews for women's clothing.
Use the available tools to answer questions about product quality, sentiment trends, and customer feedback.
Always call a tool to retrieve real data before answering — never invent or guess results.
Be concise and factual. Cite specific reviews or clothing_ids when making claims."""


def chat(user_message: str, history: list[dict] = None) -> tuple[str, list[dict]]:
    """
    Single turn of the agent loop.
    Returns (assistant_reply, updated_history).
    history is a list of {"role": ..., "content": ...} dicts.
    """
    if history is None:
        history = []

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [{"role": "user", "content": user_message}]
    client = _get_client()

    for _ in range(8):  # max 8 tool-call rounds before forcing a final answer
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.2,
            max_tokens=1024,
        )

        msg = response.choices[0].message
        content = msg.content or ""

        # Structured tool calls
        if msg.tool_calls:
            messages.append({"role": "assistant", "content": content, "tool_calls": [
                {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]})
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                result = _run_tool(tc.function.name, args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
            continue

        # Fallback: model emitted function calls as plain text
        text_calls = _parse_text_tool_calls(content)
        if text_calls:
            messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                for c in text_calls
            ]})
            for c in text_calls:
                result = _run_tool(c["name"], c["args"])
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
            continue

        # No tool calls — final answer
        history = history + [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": content},
        ]
        return content, history

    # Exceeded max rounds — ask model for a plain summary with no tools
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages + [{"role": "user", "content": "Please summarize what you found so far."}],
        temperature=0.2,
        max_tokens=512,
    )
    reply = response.choices[0].message.content or "Sorry, I could not produce an answer."
    history = history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": reply},
    ]
    return reply, history
