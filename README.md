# Career Project Advisor Agent

An agentic AI assistant that helps job seekers who are rejected by AI resume screeners (ATS).
Upload a resume, choose a target company and role, and the agent shows an estimated ATS score,
skill gaps, and three portfolio projects most likely to improve hiring chances.

## Problem
Many qualified candidates are filtered out by automated resume screening before a human sees
their resume, and they never learn why. They also do not know which projects would make them
stand out for a specific company.

## How the agent works
1. Reads the resume and extracts skills, experience level and existing projects (IBM Granite)
2. Analyzes the target company from the model's general knowledge. All company details are
   labelled as assumptions
3. Scans for role keywords using fixed rules (same input always gives the same score)
   (70% keyword match + 30% resume format checks)
4. Designs 3 tailored projects that close the skill gaps, each with a resume bullet

## New features
- Reads the company website (optional URL) and summarizes what the company does, so it also works
  for small or lesser-known companies. Private/internal addresses are blocked and robots.txt is respected
- Shows what is strong in your resume and your experience level for the target role
  (for example "Entry level: about 3 months in similar roles")
- Each project is a short brief: problem statement, why it matters, how it solves the problem, technologies used

## Dashboard
ATS score, AI rejection risk, keyword match, format score, skills found, missing keywords,
format checklist, and downloadable report.

## IBM technology
- IBM Granite (granite-4-h-small) on watsonx.ai
- watsonx.ai Runtime (Lite) on IBM Cloud, accessed through a deployment space
- ibm-watsonx-ai Python SDK

## Tech stack
Python, Streamlit, PyPDF, Requests, BeautifulSoup (scoring.py holds the deterministic ATS rules, web_research.py reads company sites)

## Setup
```
pip install -r requirements.txt
```
Copy `.env.example` to `.env` and fill in your values, then run:
```
streamlit run app.py
```

## Privacy and limitations
- Resumes are processed in memory and not stored
- The ATS score is an estimate; real systems differ
- Company information is not live data
- The tool improves preparation but cannot guarantee selection

## Future scope
Live job listings, live company news, resume rewriting, progress tracking,
multilingual support, mock interviews.
