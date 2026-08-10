# Multi-Agent Research System

A multi-agent AI research assistant built with LangChain, Google Gemini, and Streamlit.

## Features

- Multi-agent workflow for automated research
- Web search using Tavily Search API
- Webpage scraping using BeautifulSoup
- AI-generated research reports
- AI critic providing feedback on generated reports
- Download reports as Markdown or TXT
- Interactive Streamlit interface
- Deployed on Streamlit Community Cloud

---

## Tech Stack

- Python
- Streamlit
- LangChain
- LangGraph
- Google Gemini API
- Tavily Search API
- BeautifulSoup4

---

## Project Workflow

1. Search Agent searches the web for relevant sources.
2. Reader Agent scrapes the most relevant webpage.
3. Writer Agent generates a structured research report.
4. Critic Agent reviews and critiques the generated report.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/SM-247/researchcrew_multi_agent_system.git
cd researchcrew_multi_agent_system
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Run the application:

```bash
streamlit run app.py
```

---

## Live Demo

https://researchcrew-ai.streamlit.app/

---

### Pipeline
<img width="1200" height="741" alt="Screenshot 2026-08-10 192008" src="https://github.com/user-attachments/assets/12e9d36e-3afd-489e-bc11-c8bec84e0e70" />


### Generated Report
<img width="1200" height="741" alt="Screenshot 2026-08-10 192045" src="https://github.com/user-attachments/assets/09b6b2f1-20f3-4ccf-9245-f9231afca208" />


### Critic Feedback
<img width="1200" height="741" alt="Screenshot 2026-08-10 192631" src="https://github.com/user-attachments/assets/6696f174-c6d2-48a8-99f6-22c9cc87c399" />



---

## Future Improvements

- Convert the writer and critic chains into dedicated LangGraph agents
- Expand the reader agent to scrape and synthesize information from multiple sources instead of a single webpage.
- Introduce iterative refinement where the critic agent can trigger revisions to the report.
- Improve report quality with source ranking and relevance scoring.

---
## License

This project is for educational and portfolio purposes.

