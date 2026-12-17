# QueryQuest – Library and Research Support Copilot

QueryQuest is a student-friendly college library and research support copilot built with **Python**, **Streamlit**, **Pandas**, and the official **Google Gen AI Python SDK (`google-genai`)**.

> **Demonstration Data Notice:** All records in `data/books.csv`, `data/research_resources.csv`, and `data/library_faq.csv` are clearly labeled sample demonstration data created for academic project demos. They do not represent actual holdings or live policies of a specific college library.

## Features

1. **Dashboard** – Key metrics (total books, available books, research resources, categories), category breakdown, and recent session queries.
2. **AI Library Assistant** – Grounded chatbot using Google Gemini with retrieved CSV context, plus automatic local CSV search fallback when `GEMINI_API_KEY` is not set.
3. **Book Catalog** – Full catalog table displaying ID, title, author, category, ISBN, year, availability, and shelf location.
4. **Search Books** – Multi-filter search by keyword, category, availability, and publication year range.
5. **Research Resources** – Searchable academic papers and references with subject/year filters and links.
6. **Library Services** – Library timings, membership, borrowing rules, facilities, and searchable FAQs.
7. **Intelligent Query Routing** – Interactive intent router demonstrating how queries are routed across Book Search, Research Support, Library Services, General Library Assistance, or Out of Scope.
8. **Chat History** – Session-level conversation log with intent filter, search, clear, and transcript download.
9. **Data Admin** – Editable spreadsheet tables (`st.data_editor`) to update and save `books.csv`, `research_resources.csv`, and `library_faq.csv`.
10. **About QueryQuest** – Project overview, objectives, architecture, and technology stack.

## Project Structure

```text
QueryQuest/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── data/
    ├── books.csv
    ├── research_resources.csv
    └── library_faq.csv