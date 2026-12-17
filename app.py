"""
QueryQuest - Library and Research Support Copilot
A beginner-friendly college library assistant built with Python, Streamlit,
Pandas, CSV datasets, and the official Google Gen AI SDK (google-genai).
"""

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import urlparse

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
load_dotenv()

st.set_page_config(
    page_title="QueryQuest – Library and Research Support Copilot",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

BOOK_COLUMNS = [
    "book_id",
    "title",
    "author",
    "category",
    "isbn",
    "publication_year",
    "description",
    "availability",
    "shelf_location",
]

RESEARCH_COLUMNS = [
    "resource_id",
    "title",
    "author",
    "subject",
    "publication",
    "year",
    "description",
    "url",
]

FAQ_COLUMNS = [
    "question_id",
    "question",
    "answer",
    "category",
]

NAV_PAGES = [
    "Dashboard",
    "AI Library Assistant",
    "Book Catalog",
    "Search Books",
    "Research Resources",
    "Library Services",
    "Intelligent Query Routing",
    "Chat History",
    "Data Admin",
    "About QueryQuest",
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "have", "how", "i", "in", "is", "it", "me", "my", "of",
    "on", "or", "please", "show", "tell", "that", "the", "there", "this",
    "to", "us", "want", "we", "what", "when", "where", "which", "who",
    "with", "you", "your", "about", "any", "find", "get", "give", "need",
    "some", "list",
}

INTENT_KEYWORDS: Dict[str, List[str]] = {
    "Book Search": [
        "book", "books", "textbook", "author", "isbn", "shelf", "catalog",
        "available", "availability", "checked out", "copy", "edition", "read",
        "python", "java", "algorithms", "calculus", "physics", "chemistry",
        "circuits", "thermodynamics", "database", "sql", "networking",
        "operating systems", "title", "novel", "manual", "handbook",
    ],
    "Research Support": [
        "research", "paper", "papers", "journal", "article", "publication",
        "study", "thesis", "citation", "literature", "ieee", "apa", "survey",
        "benchmark", "conference", "proceedings", "resource", "resources",
        "transformer", "rag", "iot", "microgrid", "robotics", "ecg",
        "concrete", "greywater", "forecasting", "svd",
    ],
    "Library Services": [
        "hour", "hours", "timing", "timings", "open", "close", "exam",
        "borrow", "borrowing", "return", "renew", "renewal", "fine", "fines",
        "overdue", "late", "reserve", "hold", "membership", "card", "id",
        "alumni", "visitor", "wifi", "wi-fi", "print", "printer", "scan",
        "photocopy", "room", "study room", "quiet", "silent", "food", "drink",
        "lost", "damage", "reference only", "interlibrary", "rule", "rules",
        "facility", "facilities", "policy", "accessibility", "computer",
    ],
    "General Library Assistance": [
        "hello", "hi", "hey", "help", "library", "queryquest", "assist",
        "assistant", "guide", "start", "support", "desk", "librarian",
        "recommend", "suggestion", "thank", "thanks", "services",
    ],
}

OFF_TOPIC_KEYWORDS = [
    "weather", "recipe", "cook", "pizza", "movie", "cricket score",
    "football score", "stock price", "crypto", "horoscope", "joke",
    "celebrity", "gossip", "vacation", "flight ticket",
]

SYSTEM_INSTRUCTION = """You are QueryQuest, a friendly, concise digital librarian for a college library demonstration app.

Rules you must strictly follow:
1. Answer ONLY using the retrieved library context provided in the prompt. Never invent books, authors, ISBNs, shelf locations, availability statuses, research papers, URLs, or library policies.
2. Note clearly when mentioning items that these come from the demonstration library dataset.
3. If the requested book, paper, or policy is not in the retrieved context, clearly say it is unavailable in the current dataset and suggest checking with the library desk or trying another search term.
4. Keep answers clear, well-structured, and beginner-friendly for engineering students.
5. Ask a short, helpful follow-up question when appropriate (for example, narrowing a topic or filtering by availability).
6. If the student's question is unrelated to the library, books, research, or academic support, politely redirect them back to library topics.
"""


# ---------------------------------------------------------------------------
# CSV Loading & Saving Helpers
# ---------------------------------------------------------------------------
def load_csv_safe(
    filename: str, expected_columns: List[str]
) -> Tuple[pd.DataFrame, bool, str]:
    """Load a CSV file safely. Never crash if the file is missing or malformed."""
    file_path = (DATA_DIR / filename).resolve()
    if not str(file_path).startswith(str(DATA_DIR.resolve()) + os.sep):
        return pd.DataFrame(columns=expected_columns), True, f"Invalid path for {filename}."

    if not file_path.exists():
        warning = (
            f"Missing file: data/{filename}. Please ensure the CSV exists in the "
            f"data folder, or create and save rows in Data Admin."
        )
        return pd.DataFrame(columns=expected_columns), True, warning

    try:
        df = pd.read_csv(file_path, dtype=str).fillna("")
        for col in expected_columns:
            if col not in df.columns:
                df[col] = ""
        return df[expected_columns].copy(), False, ""
    except Exception as exc:
        warning = f"Could not read data/{filename}: {exc}"
        return pd.DataFrame(columns=expected_columns), False, warning


def save_csv_safe(
    filename: str, df: pd.DataFrame, expected_columns: List[str]
) -> Tuple[bool, str]:
    """Write a DataFrame safely back to its CSV file inside data/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    file_path = (DATA_DIR / filename).resolve()
    if not str(file_path).startswith(str(DATA_DIR.resolve()) + os.sep):
        return False, "Invalid destination path."

    try:
        clean_df = df.copy().fillna("")
        for col in expected_columns:
            if col not in clean_df.columns:
                clean_df[col] = ""
        clean_df = clean_df[expected_columns].astype(str)
        if filename == "research_resources.csv":
            for idx, url_val in enumerate(clean_df["url"], start=1):
                url_str = url_val.strip()
                if url_str and not is_safe_http_url(url_str):
                    return False, f"Row {idx} has an invalid URL (must start with http:// or https://)."

        temp_path = DATA_DIR / f".{filename}.tmp"
        clean_df.to_csv(temp_path, index=False, encoding="utf-8")
        temp_path.replace(file_path)
        return True, f"Saved {len(clean_df)} records to data/{filename}."
    except Exception as exc:
        return False, f"Failed to save data/{filename}: {exc}"


def is_safe_http_url(value: str) -> bool:
    """Allow only http:// and https:// URLs."""
    try:
        parsed = urlparse(value.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def get_datasets() -> Dict[str, Tuple[pd.DataFrame, bool, str]]:
    """Load all three datasets fresh so Data Admin edits reflect immediately."""
    return {
        "books": load_csv_safe("books.csv", BOOK_COLUMNS),
        "research": load_csv_safe("research_resources.csv", RESEARCH_COLUMNS),
        "faq": load_csv_safe("library_faq.csv", FAQ_COLUMNS),
    }


def show_missing_warnings(datasets: Dict[str, Tuple[pd.DataFrame, bool, str]]) -> None:
    """Display friendly warnings if any CSV file is missing or unreadable."""
    for _, (_, _, warning) in datasets.items():
        if warning:
            st.warning(warning)


# ---------------------------------------------------------------------------
# Retrieval & Intelligent Query Routing
# ---------------------------------------------------------------------------
def tokenize(text: str) -> List[str]:
    """Extract lowercase alphanumeric tokens excluding common stopwords."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def score_row(row_text: str, query_tokens: List[str], full_query: str) -> int:
    """Compute a simple, transparent keyword relevance score."""
    lower_text = row_text.lower()
    score = 0
    cleaned_query = full_query.strip().lower()
    if len(cleaned_query) >= 4 and cleaned_query in lower_text:
        score += 5
    for token in query_tokens:
        if re.search(rf"\b{re.escape(token)}\b", lower_text):
            score += 3
        elif token in lower_text:
            score += 1
    return score


def search_books_df(df: pd.DataFrame, query: str, limit: int = 5) -> pd.DataFrame:
    if df.empty or not query.strip():
        return pd.DataFrame(columns=BOOK_COLUMNS)
    tokens = tokenize(query)
    if not tokens:
        return pd.DataFrame(columns=BOOK_COLUMNS)
    scores = []
    for _, row in df.iterrows():
        combined = " ".join([
            row["book_id"], row["title"], row["author"], row["category"],
            row["isbn"], row["description"], row["availability"], row["shelf_location"],
        ])
        title_bonus = 3 * sum(1 for t in tokens if t in row["title"].lower())
        scores.append(score_row(combined, tokens, query) + title_bonus)
    temp = df.copy()
    temp["_score"] = scores
    matched = temp[temp["_score"] > 0].sort_values(by="_score", ascending=False).head(limit)
    return matched.drop(columns=["_score"])


def search_research_df(df: pd.DataFrame, query: str, limit: int = 5) -> pd.DataFrame:
    if df.empty or not query.strip():
        return pd.DataFrame(columns=RESEARCH_COLUMNS)
    tokens = tokenize(query)
    if not tokens:
        return pd.DataFrame(columns=RESEARCH_COLUMNS)
    scores = []
    for _, row in df.iterrows():
        combined = " ".join([
            row["resource_id"], row["title"], row["author"], row["subject"],
            row["publication"], row["year"], row["description"],
        ])
        title_bonus = 3 * sum(1 for t in tokens if t in row["title"].lower())
        scores.append(score_row(combined, tokens, query) + title_bonus)
    temp = df.copy()
    temp["_score"] = scores
    matched = temp[temp["_score"] > 0].sort_values(by="_score", ascending=False).head(limit)
    return matched.drop(columns=["_score"])


def search_faq_df(df: pd.DataFrame, query: str, limit: int = 4) -> pd.DataFrame:
    if df.empty or not query.strip():
        return pd.DataFrame(columns=FAQ_COLUMNS)
    tokens = tokenize(query)
    if not tokens:
        return pd.DataFrame(columns=FAQ_COLUMNS)
    scores = []
    for _, row in df.iterrows():
        combined = " ".join([row["question"], row["answer"], row["category"]])
        q_bonus = 2 * sum(1 for t in tokens if t in row["question"].lower())
        scores.append(score_row(combined, tokens, query) + q_bonus)
    temp = df.copy()
    temp["_score"] = scores
    matched = temp[temp["_score"] > 0].sort_values(by="_score", ascending=False).head(limit)
    return matched.drop(columns=["_score"])


def route_query(
    query: str,
    books_df: pd.DataFrame,
    research_df: pd.DataFrame,
    faq_df: pd.DataFrame,
) -> Dict:
    """Classify a student query and return intent, handler, scores, and matched terms."""
    lower_q = query.lower().strip()
    scores: Dict[str, int] = {intent: 0 for intent in INTENT_KEYWORDS}
    matched_terms: Dict[str, List[str]] = {intent: [] for intent in INTENT_KEYWORDS}

    for intent, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            pattern = rf"\b{re.escape(kw)}\b" if " " not in kw else re.escape(kw)
            if re.search(pattern, lower_q):
                weight = 3 if " " in kw else 2
                scores[intent] += weight
                matched_terms[intent].append(kw)

    book_hits = search_books_df(books_df, query, limit=3)
    research_hits = search_research_df(research_df, query, limit=3)
    faq_hits = search_faq_df(faq_df, query, limit=3)

    if not book_hits.empty:
        scores["Book Search"] += min(len(book_hits), 2)
    if not research_hits.empty:
        scores["Research Support"] += min(len(research_hits), 2)
    if not faq_hits.empty:
        scores["Library Services"] += min(len(faq_hits), 2)

    off_topic_hits = [kw for kw in OFF_TOPIC_KEYWORDS if kw in lower_q]
    top_intent = max(scores, key=lambda k: scores[k])
    top_score = scores[top_intent]

    if off_topic_hits and top_score < 2:
        return {
            "intent": "Out of Scope",
            "handler": "redirect_off_topic()",
            "confidence": "High",
            "scores": scores,
            "matched_terms": matched_terms,
            "off_topic_terms": off_topic_hits,
        }

    if top_score == 0:
        return {
            "intent": "General Library Assistance",
            "handler": "handle_general_query()",
            "confidence": "Low",
            "scores": scores,
            "matched_terms": matched_terms,
            "off_topic_terms": [],
        }

    handlers = {
        "Book Search": "search_books_df()",
        "Research Support": "search_research_df()",
        "Library Services": "search_faq_df()",
        "General Library Assistance": "handle_general_query()",
    }
    confidence = "High" if top_score >= 5 else ("Medium" if top_score >= 3 else "Low")
    return {
        "intent": top_intent,
        "handler": handlers[top_intent],
        "confidence": confidence,
        "scores": scores,
        "matched_terms": matched_terms,
        "off_topic_terms": [],
    }


def retrieve_context(
    query: str,
    intent: str,
    books_df: pd.DataFrame,
    research_df: pd.DataFrame,
    faq_df: pd.DataFrame,
) -> Dict[str, List[Dict]]:
    """Retrieve grounded CSV records based on the routed intent."""
    if intent == "Out of Scope":
        return {"books": [], "research": [], "faq": []}
    if intent == "Book Search":
        return {
            "books": search_books_df(books_df, query, limit=6).to_dict("records"),
            "research": search_research_df(research_df, query, limit=2).to_dict("records"),
            "faq": search_faq_df(faq_df, query, limit=1).to_dict("records"),
        }
    if intent == "Research Support":
        return {
            "books": search_books_df(books_df, query, limit=2).to_dict("records"),
            "research": search_research_df(research_df, query, limit=6).to_dict("records"),
            "faq": search_faq_df(faq_df, query, limit=2).to_dict("records"),
        }
    if intent == "Library Services":
        return {
            "books": search_books_df(books_df, query, limit=1).to_dict("records"),
            "research": search_research_df(research_df, query, limit=1).to_dict("records"),
            "faq": search_faq_df(faq_df, query, limit=5).to_dict("records"),
        }
    return {
        "books": search_books_df(books_df, query, limit=3).to_dict("records"),
        "research": search_research_df(research_df, query, limit=3).to_dict("records"),
        "faq": search_faq_df(faq_df, query, limit=3).to_dict("records"),
    }


def format_context_for_prompt(context: Dict[str, List[Dict]]) -> str:
    """Format retrieved CSV rows as plain text for Gemini grounding."""
    sections = []
    if context["books"]:
        lines = ["BOOKS (demonstration dataset):"]
        for b in context["books"]:
            lines.append(
                f"- [{b['book_id']}] {b['title']} by {b['author']} | Category: {b['category']} | "
                f"Year: {b['publication_year']} | ISBN: {b['isbn']} | "
                f"Status: {b['availability']} | Shelf: {b['shelf_location']} | {b['description']}"
            )
        sections.append("\n".join(lines))

    if context["research"]:
        lines = ["RESEARCH RESOURCES (demonstration dataset):"]
        for r in context["research"]:
            lines.append(
                f"- [{r['resource_id']}] {r['title']} by {r['author']} | Subject: {r['subject']} | "
                f"Publication: {r['publication']} ({r['year']}) | URL: {r['url']} | {r['description']}"
            )
        sections.append("\n".join(lines))

    if context["faq"]:
        lines = ["LIBRARY FAQ & POLICIES (demonstration dataset):"]
        for f in context["faq"]:
            lines.append(
                f"- [{f['question_id']}] ({f['category']}) Q: {f['question']} A: {f['answer']}"
            )
        sections.append("\n".join(lines))

    return "\n\n".join(sections) if sections else "NO MATCHING RECORDS FOUND IN THE CSV DATASETS."


def build_local_fallback_reply(intent: str, context: Dict[str, List[Dict]]) -> str:
    """Return a clear, honest response using only local CSV matches when Gemini is unavailable."""
    if intent == "Out of Scope":
        return (
            "I can only help with library books, research resources, and library services. "
            "Try asking about a textbook topic, a research paper, or borrowing rules."
        )

    parts = []
    if context["books"]:
        lines = ["**Matching books (demonstration catalog):**"]
        for b in context["books"]:
            lines.append(
                f"- **{b['title']}** ({b['book_id']}) by {b['author']} — "
                f"{b['availability']}, Shelf `{b['shelf_location']}` ({b['publication_year']})"
            )
        parts.append("\n".join(lines))

    if context["research"]:
        lines = ["**Matching research resources (demonstration dataset):**"]
        for r in context["research"]:
            lines.append(
                f"- **{r['title']}** ({r['resource_id']}) — {r['subject']}, "
                f"{r['publication']} ({r['year']})"
            )
        parts.append("\n".join(lines))

    if context["faq"]:
        lines = ["**Matching library FAQs (demonstration policy):**"]
        for f in context["faq"]:
            lines.append(f"- **{f['question']}** {f['answer']}")
        parts.append("\n".join(lines))

    if not parts:
        return (
            "No matching records were found in the local CSV datasets for your query. "
            "Try using simpler keywords, or browse the Book Catalog, Research Resources, "
            "or Library Services pages."
        )

    parts.append("Would you like to narrow this down by subject, author, or availability?")
    return "\n\n".join(parts)


def generate_assistant_reply(
    query: str,
    route_info: Dict,
    context: Dict[str, List[Dict]],
    history: List[Dict],
) -> Tuple[str, str, str]:
    """
    Generate a response via Gemini API if GEMINI_API_KEY is configured.
    Returns (reply_text, mode_label, notice_message).
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"

    if not api_key or api_key == "your_gemini_api_key_here" or genai is None:
        notice = (
            "GEMINI_API_KEY is not configured. Showing direct local CSV matches "
            "instead of an AI-generated reply."
        )
        return build_local_fallback_reply(route_info["intent"], context), "Local CSV", notice

    recent_turns = history[-4:]
    history_text = ""
    if recent_turns:
        lines = ["RECENT CONVERSATION:"]
        for item in recent_turns:
            lines.append(f"Student: {item['question']}")
            lines.append(f"QueryQuest: {item['answer']}")
        history_text = "\n".join(lines) + "\n\n"

    prompt = (
        f"DETECTED INTENT: {route_info['intent']}\n\n"
        f"{history_text}"
        f"RETRIEVED CONTEXT:\n{format_context_for_prompt(context)}\n\n"
        f"STUDENT QUESTION:\n{query}"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
            ),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            return (
                build_local_fallback_reply(route_info["intent"], context),
                "Local CSV",
                "Gemini returned an empty response. Showing direct local CSV matches instead.",
            )
        return text, "Gemini", ""
    except Exception as exc:
        notice = (
            f"Gemini API error ({exc}). Showing direct local CSV matches below instead."
        )
        return build_local_fallback_reply(route_info["intent"], context), "Local CSV", notice


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = ""
if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard"


def submit_student_query(
    question: str,
    books_df: pd.DataFrame,
    research_df: pd.DataFrame,
    faq_df: pd.DataFrame,
) -> None:
    """Route, retrieve context, answer, and record a student query."""
    clean_q = question.strip()
    if not clean_q:
        return
    route_info = route_query(clean_q, books_df, research_df, faq_df)
    context = retrieve_context(clean_q, route_info["intent"], books_df, research_df, faq_df)
    answer, mode, notice = generate_assistant_reply(
        clean_q, route_info, context, st.session_state.chat_history
    )
    st.session_state.chat_history.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "question": clean_q,
        "intent": route_info["intent"],
        "handler": route_info["handler"],
        "mode": mode,
        "notice": notice,
        "answer": answer,
        "context": context,
    })


# ---------------------------------------------------------------------------
# Page Views
# ---------------------------------------------------------------------------
def render_dashboard(books_df: pd.DataFrame, research_df: pd.DataFrame, faq_df: pd.DataFrame) -> None:
    st.title("QueryQuest Dashboard")
    st.caption(
        "Demonstration dataset: sample library records for project presentation, "
        "not live holdings of a specific college library."
    )

    total_books = len(books_df)
    available_books = int((books_df["availability"] == "Available").sum()) if not books_df.empty else 0
    total_research = len(research_df)
    total_categories = int(books_df["category"].nunique()) if not books_df.empty else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Books", total_books)
    col2.metric("Available Books", available_books)
    col3.metric("Research Resources", total_research)
    col4.metric("Library Categories", total_categories)

    st.divider()
    left, right = st.columns([3, 2])

    with left:
        st.subheader("Books by Category")
        if books_df.empty:
            st.info("No book records loaded.")
        else:
            summary = (
                books_df.groupby("category", as_index=False)
                .agg(
                    Total=("book_id", "count"),
                    Available=("availability", lambda s: (s == "Available").sum()),
                )
                .sort_values(by="Total", ascending=False)
            )
            st.dataframe(summary, width="stretch", hide_index=True)

    with right:
        st.subheader("Recent Student Queries")
        history = st.session_state.chat_history
        if not history:
            st.info("No queries asked yet in this session.")
            st.write("Try a sample question:")
            samples = [
                "Which Python programming books are available?",
                "Find research papers on renewable energy",
                "What are the regular library opening hours?",
            ]
            for sample in samples:
                if st.button(sample, key=f"dash_sample_{sample}", width="stretch"):
                    st.session_state.pending_prompt = sample
                    st.session_state.active_page = "AI Library Assistant"
                    st.rerun()
        else:
            for item in reversed(history[-6:]):
                st.markdown(f"**{item['question']}**")
                st.caption(f"{item['intent']} · {item['mode']} · {item['timestamp']}")


def render_assistant(books_df: pd.DataFrame, research_df: pd.DataFrame, faq_df: pd.DataFrame) -> None:
    st.title("AI Library Assistant")
    st.caption(
        "Ask natural-language questions about books, research resources, or library services. "
        "Answers are grounded strictly in the demonstration CSV files."
    )

    if st.session_state.pending_prompt:
        queued = st.session_state.pending_prompt
        st.session_state.pending_prompt = ""
        with st.spinner("Searching library records and generating response..."):
            submit_student_query(queued, books_df, research_df, faq_df)

    if not st.session_state.chat_history:
        st.info("Start a conversation below or choose an example question.")
        cols = st.columns(2)
        starters = [
            "Show available books on machine learning",
            "Are there any papers about RAG or chatbots?",
            "How many books can an undergraduate borrow?",
            "Can I check out Reference Only books?",
        ]
        for idx, text in enumerate(starters):
            if cols[idx % 2].button(text, key=f"starter_{idx}",width="stretch"):
                with st.spinner("Searching library records..."):
                    submit_student_query(text, books_df, research_df, faq_df)
                st.rerun()

    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            st.caption(f"{entry['intent']} · {entry['mode']} · {entry['timestamp']}")
            if entry["notice"]:
                st.warning(entry["notice"])
            st.markdown(entry["answer"])
            ctx = entry["context"]
            total_sources = len(ctx["books"]) + len(ctx["research"]) + len(ctx["faq"])
            if total_sources > 0:
                with st.expander(f"Grounded sources used ({total_sources})"):
                    for b in ctx["books"]:
                        st.write(
                            f"Book [{b['book_id']}]: {b['title']} by {b['author']} "
                            f"({b['availability']}, Shelf {b['shelf_location']})"
                        )
                    for r in ctx["research"]:
                        st.write(
                            f"Research [{r['resource_id']}]: {r['title']} "
                            f"({r['subject']}, {r['year']})"
                        )
                    for f in ctx["faq"]:
                        st.write(f"FAQ [{f['question_id']}]: {f['question']}")

    user_input = st.chat_input("Ask about books, research papers, or library services...")
    if user_input:
        with st.spinner("Searching library records and generating response..."):
            submit_student_query(user_input, books_df, research_df, faq_df)
        st.rerun()


def render_catalog(books_df: pd.DataFrame) -> None:
    st.title("Book Catalog")
    st.caption("Complete demonstration book catalog loaded from data/books.csv.")
    if books_df.empty:
        st.info("No books available to display.")
        return

    avail_count = int((books_df["availability"] == "Available").sum())
    checked_count = int((books_df["availability"] == "Checked Out").sum())
    ref_count = int((books_df["availability"] == "Reference Only").sum())
    st.write(
        f"**{len(books_df)}** total books · **{avail_count}** available · "
        f"**{checked_count}** checked out · **{ref_count}** reference only"
    )

    display_cols = [
        "book_id", "title", "author", "category",
        "isbn", "publication_year", "availability", "shelf_location",
    ]
    st.dataframe(books_df[display_cols], width="stretch", hide_index=True)

    st.download_button(
        "Download books.csv",
        data=books_df.to_csv(index=False).encode("utf-8"),
        file_name="books.csv",
        mime="text/csv",
    )


def render_search_books(books_df: pd.DataFrame) -> None:
    st.title("Search Books")
    st.caption("Search by title, author, category, ISBN, or description keywords.")
    if books_df.empty:
        st.info("No books available to search.")
        return

    keyword = st.text_input("Keyword search", placeholder="e.g., Python, circuits, Sharma, AI-B1")
    col1, col2, col3 = st.columns(3)
    categories = ["All"] + sorted(c for c in books_df["category"].unique() if c)
    selected_cat = col1.selectbox("Category", categories)
    selected_status = col2.selectbox(
        "Availability", ["All", "Available", "Checked Out", "Reference Only"]
    )
    sort_by = col3.selectbox("Sort by", ["Title (A-Z)", "Year (Newest)", "Year (Oldest)"])

    years = pd.to_numeric(books_df["publication_year"], errors="coerce").dropna().astype(int)
    min_y, max_y = (int(years.min()), int(years.max())) if not years.empty else (2000, 2025)
    if min_y < max_y:
        year_range = st.slider("Publication year range", min_y, max_y, (min_y, max_y))
    else:
        year_range = (min_y, max_y)

    filtered = books_df.copy()
    filtered["_year_num"] = pd.to_numeric(filtered["publication_year"], errors="coerce").fillna(min_y).astype(int)
    filtered = filtered[
        (filtered["_year_num"] >= year_range[0]) & (filtered["_year_num"] <= year_range[1])
    ]

    if selected_cat != "All":
        filtered = filtered[filtered["category"] == selected_cat]
    if selected_status != "All":
        filtered = filtered[filtered["availability"] == selected_status]
    if keyword.strip():
        kw = keyword.strip().lower()
        mask = filtered.apply(
            lambda r: kw in " ".join([
                r["title"], r["author"], r["category"], r["isbn"],
                r["description"], r["shelf_location"], r["book_id"],
            ]).lower(),
            axis=1,
        )
        filtered = filtered[mask]

    if sort_by == "Title (A-Z)":
        filtered = filtered.sort_values(by="title")
    elif sort_by == "Year (Newest)":
        filtered = filtered.sort_values(by="_year_num", ascending=False)
    else:
        filtered = filtered.sort_values(by="_year_num", ascending=True)

    st.write(f"Showing **{len(filtered)}** matching book(s).")
    if filtered.empty:
        st.info("No books matched your filters. Try clearing a filter or using broader terms.")
        return

    for _, row in filtered.iterrows():
        with st.container(border=True):
            st.markdown(f"**{row['title']}** — {row['author']}")
            st.caption(
                f"{row['book_id']} · {row['category']} · {row['publication_year']} · "
                f"ISBN {row['isbn']} · {row['availability']} · Shelf {row['shelf_location']}"
            )
            st.write(row["description"])


def render_research_resources(research_df: pd.DataFrame) -> None:
    st.title("Research Resources")
    st.caption(
        "Demonstration research papers loaded from data/research_resources.csv. "
        "External links point to example.org placeholder URLs."
    )
    if research_df.empty:
        st.info("No research resources loaded.")
        return

    col1, col2, col3 = st.columns([2, 1, 1])
    query = col1.text_input("Search papers", placeholder="e.g., RAG, solar, robotics, author")
    subjects = ["All"] + sorted(s for s in research_df["subject"].unique() if s)
    subject = col2.selectbox("Subject", subjects)
    years = ["All"] + sorted((y for y in research_df["year"].unique() if y), reverse=True)
    year = col3.selectbox("Year", years)

    filtered = research_df.copy()
    if subject != "All":
        filtered = filtered[filtered["subject"] == subject]
    if year != "All":
        filtered = filtered[filtered["year"] == year]
    if query.strip():
        kw = query.strip().lower()
        filtered = filtered[
            filtered.apply(
                lambda r: kw in " ".join([
                    r["title"], r["author"], r["subject"],
                    r["publication"], r["description"],
                ]).lower(),
                axis=1,
            )
        ]

    st.write(f"Showing **{len(filtered)}** resource(s).")
    for _, row in filtered.iterrows():
        with st.container(border=True):
            st.markdown(f"**{row['title']}**")
            st.caption(
                f"{row['resource_id']} · {row['author']} · {row['subject']} · "
                f"{row['publication']} ({row['year']})"
            )
            st.write(row["description"])
            if is_safe_http_url(row["url"]):
                st.link_button("Open demonstration link", row["url"])


def render_library_services(faq_df: pd.DataFrame) -> None:
    st.title("Library Services")
    st.caption("Sample library guidelines and FAQs loaded from data/library_faq.csv (demo policy).")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Timings (Demo)")
        st.write("- **Monday – Friday:** 8:00 AM – 8:00 PM")
        st.write("- **Saturday:** 9:00 AM – 5:00 PM")
        st.write("- **Sunday & Holidays:** Closed")
        st.write("- **Exam Weeks:** Weekdays until 11:00 PM, Saturday until 8:00 PM")

        st.subheader("Membership (Demo)")
        st.write("- Activate with a valid college student ID at the circulation desk.")
        st.write("- Alumni and visitors may request a day reading pass.")

    with c2:
        st.subheader("Borrowing Rules (Demo)")
        st.write("- **Undergraduates:** Up to 4 books for 14 days (1 renewal of 7 days).")
        st.write("- **Postgraduates & Faculty:** Up to 8 books for 28 days.")
        st.write("- **Reference Only:** In-library reading use only.")
        st.write("- **Overdue Fine:** $0.25 per book per day.")

        st.subheader("Facilities (Demo)")
        st.write("- 6 bookable group study rooms, silent 3rd-floor reading zone.")
        st.write("- Campus Wi-Fi, 24 desktop workstations, printing & free scanning.")

    st.divider()
    st.subheader("Frequently Asked Questions")
    if faq_df.empty:
        st.info("No FAQ entries loaded.")
        return

    search = st.text_input("Filter FAQs", placeholder="Search timings, fines, Wi-Fi, citations...")
    cats = ["All"] + sorted(c for c in faq_df["category"].unique() if c)
    cat = st.selectbox("FAQ Category", cats)

    filtered = faq_df.copy()
    if cat != "All":
        filtered = filtered[filtered["category"] == cat]
    if search.strip():
        kw = search.strip().lower()
        filtered = filtered[
            filtered.apply(
                lambda r: kw in f"{r['question']} {r['answer']} {r['category']}".lower(),
                axis=1,
            )
        ]

    for _, row in filtered.iterrows():
        with st.expander(f"{row['question']}  ({row['category']})"):
            st.write(row["answer"])


def render_query_routing(
    books_df: pd.DataFrame, research_df: pd.DataFrame, faq_df: pd.DataFrame
) -> None:
    st.title("Intelligent Query Routing")
    st.caption(
        "Test how QueryQuest classifies student questions and selects the matching handler."
    )

    test_query = st.text_input(
        "Enter a sample question to inspect routing",
        value="Do you have available books on database systems?",
    )

    if test_query.strip():
        info = route_query(test_query, books_df, research_df, faq_df)
        ctx = retrieve_context(test_query, info["intent"], books_df, research_df, faq_df)

        c1, c2, c3 = st.columns(3)
        c1.metric("Detected Intent", info["intent"])
        c2.metric("Confidence", info["confidence"])
        c3.metric("Target Handler", info["handler"])

        st.subheader("Intent Score Breakdown")
        score_rows = [
            {
                "Intent": intent,
                "Score": score,
                "Matched Keywords": ", ".join(info["matched_terms"].get(intent, [])) or "—",
            }
            for intent, score in info["scores"].items()
        ]
        st.dataframe(pd.DataFrame(score_rows), width="stretch", hide_index=True)

        st.subheader("Retrieved Context Preview")
        st.write(
            f"Books: **{len(ctx['books'])}** · Research: **{len(ctx['research'])}** · "
            f"FAQs: **{len(ctx['faq'])}**"
        )
        if ctx["books"]:
            st.dataframe(pd.DataFrame(ctx["books"])[["book_id", "title", "availability", "shelf_location"]], width="stretch", hide_index=True)
        if ctx["research"]:
            st.dataframe(pd.DataFrame(ctx["research"])[["resource_id", "title", "subject", "year"]], width="stretch", hide_index=True)
        if ctx["faq"]:
            st.dataframe(pd.DataFrame(ctx["faq"])[["question_id", "question", "category"]], width="stretch", hide_index=True)

        if st.button("Send this query to AI Library Assistant", type="primary"):
            st.session_state.pending_prompt = test_query
            st.session_state.active_page = "AI Library Assistant"
            st.rerun()

    st.divider()
    st.subheader("Routing Reference")
    ref = pd.DataFrame([
        {"Intent": "Book Search", "Dataset": "books.csv", "Handler": "search_books_df()", "Example": "Is there an available Python book?"},
        {"Intent": "Research Support", "Dataset": "research_resources.csv", "Handler": "search_research_df()", "Example": "Find papers on solar microgrids."},
        {"Intent": "Library Services", "Dataset": "library_faq.csv", "Handler": "search_faq_df()", "Example": "What is the overdue fine?"},
        {"Intent": "General Library Assistance", "Dataset": "All CSVs", "Handler": "handle_general_query()", "Example": "Hello, how can you help me?"},
        {"Intent": "Out of Scope", "Dataset": "None", "Handler": "redirect_off_topic()", "Example": "What is the weather tomorrow?"},
    ])
    st.dataframe(ref, width="stretch", hide_index=True)


def render_chat_history() -> None:
    st.title("Chat History")
    st.caption("Conversation history stored for the current browser session.")

    history = st.session_state.chat_history
    if not history:
        st.info("No messages recorded yet. Visit AI Library Assistant to ask a question.")
        return

    col1, col2, col3 = st.columns([2, 1, 1])
    search = col1.text_input("Search history", placeholder="Filter by question or answer...")
    intents = ["All"] + sorted({h["intent"] for h in history})
    selected_intent = col2.selectbox("Filter by intent", intents)
    if col3.button("Clear History", width="stretch"):
        st.session_state.chat_history = []
        st.rerun()

    filtered = [
        h for h in reversed(history)
        if (selected_intent == "All" or h["intent"] == selected_intent)
        and (not search.strip() or search.lower() in (h["question"] + " " + h["answer"]).lower())
    ]

    transcript = "\n\n".join(
        f"[{h['timestamp']}] ({h['intent']} | {h['mode']})\nStudent: {h['question']}\nQueryQuest: {h['answer']}"
        for h in history
    )
    st.download_button(
        "Download transcript (.txt)",
        data=transcript.encode("utf-8"),
        file_name="queryquest_chat_history.txt",
        mime="text/plain",
    )

    for idx, item in enumerate(filtered):
        with st.expander(f"{item['question']}  ·  {item['intent']}  ·  {item['timestamp']}", expanded=(idx == 0)):
            if item["notice"]:
                st.warning(item["notice"])
            st.markdown(item["answer"])


def render_data_admin(
    books_df: pd.DataFrame, research_df: pd.DataFrame, faq_df: pd.DataFrame
) -> None:
    st.title("Data Admin")
    st.caption("Edit and save demonstration library records directly back to the CSV files in data/.")

    tab_books, tab_research, tab_faq = st.tabs([
        "Books (books.csv)",
        "Research Resources (research_resources.csv)",
        "Library FAQ (library_faq.csv)",
    ])

    with tab_books:
        edited_books = st.data_editor(
            books_df,
            num_rows="dynamic",
            width="stretch",
            key="editor_books",
        )
        if st.button("Save books.csv", type="primary"):
            ok, msg = save_csv_safe("books.csv", edited_books, BOOK_COLUMNS)
            (st.success if ok else st.error)(msg)
            if ok:
                st.rerun()

    with tab_research:
        edited_research = st.data_editor(
            research_df,
            num_rows="dynamic",
            width="stretch",
            key="editor_research",
        )
        if st.button("Save research_resources.csv", type="primary"):
            ok, msg = save_csv_safe("research_resources.csv", edited_research, RESEARCH_COLUMNS)
            (st.success if ok else st.error)(msg)
            if ok:
                st.rerun()

    with tab_faq:
        edited_faq = st.data_editor(
            faq_df,
            num_rows="dynamic",
            width="stretch",
            key="editor_faq",
        )
        if st.button("Save library_faq.csv", type="primary"):
            ok, msg = save_csv_safe("library_faq.csv", edited_faq, FAQ_COLUMNS)
            (st.success if ok else st.error)(msg)
            if ok:
                st.rerun()


def render_about() -> None:
    st.title("About QueryQuest")
    st.write(
        "QueryQuest is an AI-powered Library and Research Support Copilot designed as a "
        "clean, beginner-friendly engineering project for a college library."
    )

    st.subheader("Objectives")
    st.write(
        "- Help students quickly locate textbooks, check availability, and find shelf locations.\n"
        "- Surface relevant research papers and academic references by subject and year.\n"
        "- Answer common questions about library timings, membership, borrowing rules, and facilities.\n"
        "- Ground AI answers strictly in retrieved CSV records so the assistant never invents holdings."
    )

    st.subheader("How It Works")
    st.code(
        "Student Query -> Intelligent Query Router -> CSV Retrieval (Pandas) -> Gemini API -> Grounded Reply",
        language="text",
    )

    st.subheader("Technologies Used")
    st.write(
        "- **Python 3** — Core programming language\n"
        "- **Streamlit** — Interactive web interface and `st.data_editor`\n"
        "- **Pandas** — CSV loading, filtering, aggregation, and saving\n"
        "- **Google Gen AI SDK (`google-genai`)** — Gemini API integration\n"
        "- **python-dotenv** — Environment variable loading for `GEMINI_API_KEY`\n"
        "- **CSV Files** — Lightweight local storage inside `/data`"
    )

    st.info(
        "All books, research resources, and library policies included with QueryQuest are "
        "demonstration records created strictly for project showcase and testing."
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation & Main Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    datasets = get_datasets()
    books_df, _, _ = datasets["books"]
    research_df, _, _ = datasets["research"]
    faq_df, _, _ = datasets["faq"]

    with st.sidebar:
        st.title("QueryQuest")
        st.caption("Library & Research Support Copilot")
        st.divider()
        current_index = NAV_PAGES.index(st.session_state.active_page)
        selected = st.radio(
            "Navigation",
            NAV_PAGES,
            index=current_index,
            label_visibility="collapsed",
        )
        st.session_state.active_page = selected
        st.divider()
        st.caption("Demo dataset · CSV storage")

    show_missing_warnings(datasets)

    page = st.session_state.active_page
    if page == "Dashboard":
        render_dashboard(books_df, research_df, faq_df)
    elif page == "AI Library Assistant":
        render_assistant(books_df, research_df, faq_df)
    elif page == "Book Catalog":
        render_catalog(books_df)
    elif page == "Search Books":
        render_search_books(books_df)
    elif page == "Research Resources":
        render_research_resources(research_df)
    elif page == "Library Services":
        render_library_services(faq_df)
    elif page == "Intelligent Query Routing":
        render_query_routing(books_df, research_df, faq_df)
    elif page == "Chat History":
        render_chat_history()
    elif page == "Data Admin":
        render_data_admin(books_df, research_df, faq_df)
    elif page == "About QueryQuest":
        render_about()


if __name__ == "__main__":
    main()