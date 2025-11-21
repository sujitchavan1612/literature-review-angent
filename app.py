# app.py
from dotenv import load_dotenv
from crewai import Agent, Task, Crew
from typing import List, Dict
import time
import os

from src.fetchers.arxiv import search_arxiv
from src.fetchers.semantic_scholar import search_semantic_scholar

load_dotenv()  


def make_summarizer_agent() -> Agent:
    return Agent(
        role="Academic summarizer",
        goal="Summarize research papers with structured clarity.",
        backstory="You are an expert academic summarizer for scientific literature."
    )


def summarize_papers_with_crew(papers: List[Dict]) -> List[Dict]:
    summaries = []
    agent = make_summarizer_agent()

    for idx, paper in enumerate(papers, start=1):
        title = paper.get("title", "Untitled")
        pdf_url = paper.get("pdf_url")

        description = (
            f"Paper title: {title}\n\n"
            + (f"PDF: {pdf_url}\n\n" if pdf_url else "")
            + "Task: Provide a concise academic summary (3–5 sentences), "
              "a short bullet list of key contributions (2–4 bullets), "
              "and a one-line confidence estimate."
        )

        task = Task(
            description=description,
            expected_output="Summary, key contributions, confidence.",
            agent=agent,
        )

        crew = Crew(agents=[agent], tasks=[task])

        # FIXED: New API uses kickoff()
        try:
            print(f"\n[{idx}/{len(papers)}] Summarizing: {title}")
            result = crew.kickoff()
            summaries.append({
                "title": title,
                "pdf_url": pdf_url,
                "summary": str(result)
            })
            time.sleep(0.5)
        except Exception as e:
            summaries.append({
                "title": title,
                "pdf_url": pdf_url,
                "summary": f"[Error summarizing: {e}]"
            })

    return summaries


def run_app():
    print("=== CrewAI Literature Review Agent ===")
    query = input("Enter research topic: ").strip()
    if not query:
        print("No query entered. Exiting.")
        return

    print("\nSearching arXiv...")
    arxiv_hits = search_arxiv(query)
    print(f"Found {len(arxiv_hits)} arXiv results.")

    print("\nSearching Semantic Scholar...")
    semantic_hits = search_semantic_scholar(query)
    print(f"Found {len(semantic_hits)} Semantic Scholar results.")

    combined = {p["title"]: p for p in (arxiv_hits + semantic_hits) if "title" in p}
    papers = list(combined.values())

    if not papers:
        print("No papers found.")
        return

    papers_to_summarize = papers[:5]

    print(f"\nSummarizing top {len(papers_to_summarize)} papers...\n")
    summaries = summarize_papers_with_crew(papers_to_summarize)

    print("\n\n=== Structured Literature Review ===\n")
    for i, s in enumerate(summaries, start=1):
        print(f"{i}. {s['title']}")
        if s.get("pdf_url"):
            print(f"   PDF: {s['pdf_url']}")
        print("   Summary:")
        print("    " + s["summary"].replace("\n", "\n    "))
        print("\n" + ("-" * 60) + "\n")

    print("Done.")
