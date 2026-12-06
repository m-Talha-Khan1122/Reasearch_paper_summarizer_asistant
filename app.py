
import os
import streamlit as st

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate


# --------------------------------------------------
# Configuration
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="Research Paper AI Assistant",
    page_icon="📘",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# --------------------------------------------------
# Professional Blue Theme
# --------------------------------------------------

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(135deg, #EAF3FF 0%, #DCEBFA 100%);
    color: #142D4E;
}

/* Main content */
.block-container {
    max-width: 950px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Header */
h1 {
    color: #102D50 !important;
    font-size: 2.5rem !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #174A7C !important;
    font-weight: 700 !important;
}

/* General text */
p, label, span {
    font-family: "Segoe UI", Arial, sans-serif;
}

.stMarkdown p {
    color: #304761;
    line-height: 1.7;
}

/* Input labels */
.stSelectbox label,
.stTextInput label,
.stTextArea label,
.stRadio label {
    color: #173B61 !important;
    font-weight: 650 !important;
}

/* Text input */
div[data-baseweb="input"] {
    background-color: #FFFFFF;
    border: 1px solid #AFC7E0;
    border-radius: 10px;
}

div[data-baseweb="input"] input {
    color: #142D4E !important;
}

/* Dropdown */
div[data-baseweb="select"] > div {
    background-color: #FFFFFF;
    border: 1px solid #AFC7E0;
    border-radius: 10px;
    color: #142D4E;
}

/* Dropdown selected text */
div[data-baseweb="select"] span {
    color: #142D4E !important;
}

/* Radio buttons */
div[role="radiogroup"] label {
    color: #173B61 !important;
}

/* Generate button */
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #155A9C, #247BC0);
    color: #FFFFFF !important;
    border: none;
    border-radius: 12px;
    min-height: 3.2rem;
    font-size: 1.05rem;
    font-weight: 750;
    box-shadow: 0 4px 12px rgba(21, 90, 156, 0.20);
    transition: all 0.2s ease;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(90deg, #104675, #155A9C);
    color: #FFFFFF !important;
    border: none;
    transform: translateY(-1px);
}

/* Output card */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #C5D9EC;
    border-radius: 16px;
    padding: 20px;
}

/* Output text */
.stMarkdown {
    color: #243B53;
}

/* Divider */
hr {
    border-color: #B9CFE5;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Footer */
.footer {
    color: #526E89;
    text-align: center;
    font-size: 0.85rem;
    padding-top: 15px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Gemini API Configuration
# --------------------------------------------------

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL")

if not api_key or not model_name:
    st.error(
        "Gemini API key or model is missing. "
        "Please check your .env file."
    )
    st.stop()

try:
    model = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.2
    )

except Exception as e:
    st.error(f"Could not initialize Gemini: {e}")
    st.stop()


# --------------------------------------------------
# Application Header
# --------------------------------------------------

st.title("Research Paper Summarizer")

st.markdown(
    "### Understand research. Explore ideas. Learn faster."
)

st.markdown(
    "Analyze research papers from **any academic field**, "
    "including medical science, computer science, engineering, "
    "biology, physics, and artificial intelligence."
)

st.divider()


# --------------------------------------------------
# Research Paper Input Form
# --------------------------------------------------

st.subheader("Enter Research Paper Details")

with st.form("research_form"):

    paper_input = st.text_input(
        "Research Paper Title",
        placeholder="Example: Attention Is All You Need",
        help="Enter the title of any research paper."
    )

    field_input = st.text_input(
        "Research Field (Optional)",
        placeholder="Example: Medical Science, AI, Biology, Engineering",
        help="Leave blank if you want Gemini to identify the field."
    )

    style_input = st.selectbox(
        "Explanation Style",
        [
            "Beginner-Friendly",
            "Technical",
            "Code-Oriented",
            "Mathematical"
        ]
    )

    length_input = st.selectbox(
        "Summary Length",
        [
            "Short (1-2 paragraphs)",
            "Medium (3-5 paragraphs)",
            "Long (detailed explanation)"
        ]
    )

    submitted = st.form_submit_button(
        "Generate Research Summary",
        use_container_width=True
    )


# --------------------------------------------------
# Prompt Template
# --------------------------------------------------

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expert academic research assistant.

        Your task is to explain research papers from ANY academic
        discipline, including:

        - Medical and Health Sciences
        - Computer Science and Artificial Intelligence
        - Engineering
        - Biology and Biotechnology
        - Physics and Chemistry
        - Mathematics
        - Social Sciences
        - Economics and Business
        - Environmental Sciences
        - Other academic disciplines

        Follow these rules carefully:

        1. Focus on the exact research paper title provided.
        2. Do not invent authors, publication dates, experiments,
           statistics, results, or citations.
        3. If you cannot confidently identify the exact paper,
           clearly tell the user that the paper needs verification.
        4. Distinguish established information from uncertain details.
        5. Do not pretend that you have accessed or read the original
           paper if its contents have not been provided.
        6. Adapt the explanation to the selected academic style.
        7. Follow the requested summary length.
        8. Use clear Markdown headings and readable formatting.
        9. Explain difficult concepts with examples where appropriate.
        10. For medical research, do not present research findings
            as personal medical advice.

        Organize the explanation using these sections when relevant:

        1. Introduction
        2. Research Problem
        3. Objectives
        4. Proposed Methodology
        5. Key Contributions
        6. Results and Findings
        7. Limitations
        8. Conclusion

        Adapt the sections to the type of research paper.
        Do not force irrelevant sections into the answer.

        Return only the research explanation in Markdown.
        """
    ),
    (
        "human",
        """
        Research Paper Title: {paper_title}

        Research Field: {research_field}

        Explanation Style: {explanation_style}

        Required Summary Length: {summary_length}

        Please explain this research paper according to the
        instructions provided.
        """
    )
])


# --------------------------------------------------
# Generate Research Summary
# --------------------------------------------------

if submitted:

    if not paper_input.strip():
        st.warning("Please enter a research paper title.")

    else:

        chain = prompt | model

        try:

            with st.spinner(
                "🔍 Gemini is preparing your research explanation..."
            ):

                result = chain.invoke({
                    "paper_title": paper_input.strip(),
                    "research_field": (
                        field_input.strip()
                        if field_input.strip()
                        else "Identify automatically if possible"
                    ),
                    "explanation_style": style_input,
                    "summary_length": length_input
                })

            # Extract text from Gemini response
            if isinstance(result.content, str):

                answer = result.content

            elif isinstance(result.content, list):

                text_parts = []

                for block in result.content:

                    if isinstance(block, dict):
                        if (
                            block.get("type") == "text"
                            and isinstance(block.get("text"), str)
                        ):
                            text_parts.append(block["text"])

                answer = "\n\n".join(text_parts)

            else:
                answer = str(result.content)

            # Display result
            st.divider()

            st.subheader("Research Paper Summary")

            if answer.strip():

                with st.container(border=True):

                    st.markdown(answer)

                st.success("Research explanation generated successfully!")

            else:

                st.warning(
                    "Gemini returned an empty response. Please try again."
                )

        except Exception as e:

            st.error(
                "Unable to generate the research summary. "
                "Please check your internet connection and Gemini API settings."
            )

            st.caption(f"Technical details: {str(e)}")


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="footer">'
    'Research Paper AI Assistant | Powered by Gemini AI'
    '</div>',
    unsafe_allow_html=True
)
