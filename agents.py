from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
from dotenv import load_dotenv

load_dotenv()

# Model Setup
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

# 1st Agent
def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search],
        system_prompt="""
You are a web research assistant.

You MUST use the available web_search tool.

Never answer from your own knowledge.

Always search the web first.

Return the search results exactly as produced by the tool, including:
- Title
- URL
- Snippet
"""
    )

# 2nd Agent
def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url]
    )

# Writer Chain

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources
For the Sources section:
- List every URL provided in the research exactly as given.
- Do not invent URLs.
- Do not omit URLs.
Be detailed, factual and professional."""),
])

writer_chain = writer_prompt | llm | StrOutputParser()

# Critic Chain

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below.

Report:
{report}

Evaluate it fairly based on:

- Accuracy
- Completeness
- Clarity
- Organization
- Quality of sources

Scoring Guide:

9-10: Excellent, comprehensive, well-organized.
7-8: Good report with only minor improvements needed.
5-6: Average report with noticeable weaknesses.
3-4: Poor report with major missing information.
1-2: Very poor or largely incorrect.

Respond exactly in this format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One-line Verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()