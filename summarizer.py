def summarize_text(text, max_sentences=5):
    sentences = text.split(".")
    return ". ".join(sentences[:max_sentences]) + "."
