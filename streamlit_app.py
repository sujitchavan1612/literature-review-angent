import sys, os
sys.path.append(os.path.join(os.getcwd(), "src"))

import streamlit as st
from dotenv import load_dotenv

from src.fetchers.arxiv import search_arxiv
from src.fetchers.semantic_scholar import search_semantic_scholar

from crewai import Agent, Task, Crew

load_dotenv()

# Create summarizer agent
def make_summarizer_agent():
    return Agent(
        role="Academic summarizer",
        goal="Provide concise summaries of research papers.",
        backstory="You are an AI research assistant."
    )

def summarize_text(title, pdf_url=None):
    agent = make_summarizer_agent()

    description = (
        f"Paper title: {title}\n"
        + (f"PDF: {pdf_url}\n" if pdf_url else "")
        + "Summarize in 5 sentences and list key contributions."
    )

    task = Task(
        description=description,
        expected_output="5 sentence summary + bullet points.",
        agent=agent,
    )

    crew = Crew(agents=[agent], tasks=[task])

    try:
        result = crew.kickoff()   # crew.run() replaced by kickoff()
        return str(result)
    except Exception as e:
        return f"Error: {e}"


# ---------------- UI ----------------

st.title("📚 AI Literature Review Bot (CrewAI)")

query = st.text_input("Enter research topic:")

if st.button("Search Papers"):
    if not query.strip():
        st.error("Please enter a topic.")
    else:
        st.write("🔍 Searching sources...")
        arxiv_results = search_arxiv(query)
        semantic_results = search_semantic_scholar(query)

        papers = arxiv_results + semantic_results
        
        if not papers:
            st.error("No papers found.")
        else:
            st.success(f"Found {len(papers)} papers!")
            for paper in papers:
                title = paper.get("title")
                pdf_url = paper.get("pdf_url")

                with st.expander(title):
                    st.write(f"**PDF:** {pdf_url}")

                    if st.button(f"Summarize: {title}", key=title):
                        summary = summarize_text(title, pdf_url)
                        st.write("### Summary")
                        st.write(summary)
