import sys, os
sys.path.append(os.path.join(os.getcwd(), "src"))

import streamlit as st
from crewai import Agent, Task, Crew
from fetchers.arxiv import search_arxiv
from fetchers.semantic_scholar import search_semantic_scholar

# Get key from Render environment
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def make_summarizer_agent():
    return Agent(
        role="Academic summarizer",
        goal="Provide concise summaries of research papers.",
        backstory="You are an AI research assistant.",
        verbose=True
    )

def summarize_text(title, pdf_url=None):
    agent = make_summarizer_agent()

    task = Task(
        description=f"Summarize: {title}\nPDF: {pdf_url}",
        expected_output="5 sentence summary + bullet points.",
        agent=agent,
    )

    crew = Crew(agents=[agent], tasks=[task])
    try:
        return str(crew.kickoff())
    except Exception as e:
        return f"Error: {e}"

# UI
st.title("📚 AI Literature Review Bot (Crew AI)")
query = st.text_input("Enter research topic:")

if st.button("Search"):
    papers = search_arxiv(query) + search_semantic_scholar(query)

    if not papers:
        st.error("No papers found.")
    else:
        for paper in papers:
            with st.expander(paper["title"]):
                if st.button(f"Summarize", key=paper["title"]):
                    summary = summarize_text(paper["title"], paper.get("pdf_url"))
                    st.write(summary)
