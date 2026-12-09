"""Deterministic skill detection and ATS scoring.
Same resume + same role/job description always gives the same result."""
import re

SKILLS = {
    "python": ["python"],
    "sql": ["sql", "mysql", "postgresql", "postgres", "sql server", "t-sql", "sqlite"],
    "excel": ["excel", "ms excel", "microsoft excel", "advanced excel", "spreadsheets", "vlookup", "pivot table", "pivot tables"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "looker": ["looker", "looker studio", "data studio"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "matplotlib": ["matplotlib", "seaborn"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "statistics": ["statistics", "statistical analysis", "hypothesis testing", "regression"],
    "data visualization": ["data visualization", "data visualisation", "dashboards", "dashboard"],
    "data cleaning": ["data cleaning", "data cleansing", "data wrangling", "data preprocessing", "data preparation"],
    "eda": ["eda", "exploratory data analysis"],
    "a/b testing": ["a/b testing", "ab testing", "a/b test"],
    "r": ["r programming", "rstudio", "r language"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "neural networks"],
    "tensorflow": ["tensorflow", "keras"],
    "pytorch": ["pytorch"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision", "opencv"],
    "generative ai": ["llm", "llms", "large language models", "generative ai", "genai", "langchain"],
    "git": ["git", "github", "gitlab"],
    "java": ["java"],
    "javascript": ["javascript", "js", "es6"],
    "typescript": ["typescript"],
    "c++": ["c++"],
    "c#": ["c#"],
    "go": ["golang"],
    "kotlin": ["kotlin"],
    "swift": ["swift"],
    "react": ["react", "reactjs", "react.js"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vuejs", "vue.js"],
    "node.js": ["node.js", "nodejs", "node js"],
    "express": ["express", "express.js"],
    "django": ["django"],
    "flask": ["flask"],
    "fastapi": ["fastapi"],
    "spring boot": ["spring boot", "springboot", "spring"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "tailwind": ["tailwind", "tailwind css"],
    "bootstrap": ["bootstrap"],
    "rest api": ["rest api", "rest apis", "restful", "api", "apis"],
    "graphql": ["graphql"],
    "mongodb": ["mongodb", "nosql"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "linux": ["linux", "unix", "bash", "shell scripting"],
    "ci/cd": ["ci/cd", "cicd", "jenkins", "github actions"],
    "terraform": ["terraform"],
    "etl": ["etl", "elt", "data pipeline", "data pipelines"],
    "spark": ["spark", "pyspark"],
    "airflow": ["airflow"],
    "data warehousing": ["data warehouse", "data warehousing", "bigquery", "snowflake", "redshift"],
    "networking": ["networking", "tcp/ip"],
    "cybersecurity": ["cybersecurity", "cyber security", "information security"],
    "penetration testing": ["penetration testing", "pentesting", "ethical hacking"],
    "siem": ["siem", "splunk"],
    "wireshark": ["wireshark"],
    "owasp": ["owasp"],
    "selenium": ["selenium"],
    "testing": ["test automation", "manual testing", "unit testing", "pytest", "junit", "test cases"],
    "figma": ["figma"],
    "ui/ux": ["ui/ux", "ux design", "ui design", "user research", "wireframing", "prototyping"],
    "android": ["android", "android studio"],
    "flutter": ["flutter"],
    "business analysis": ["business analysis", "requirements gathering", "stakeholder management"],
    "jira": ["jira"],
    "agile": ["agile", "scrum"],
    "communication": ["communication skills", "communication", "presentation skills"],
    "problem solving": ["problem solving", "problem-solving"],
    "google analytics": ["google analytics", "ga4"],
    "product analytics": ["mixpanel", "amplitude", "product analytics"],
    "dsa": ["data structures", "algorithms", "dsa"],
    "oop": ["oop", "object oriented", "object-oriented"],
    "system design": ["system design"],
}

ROLE_PROFILES = [
    (["data engineer"], ["sql", "python", "etl", "spark", "data warehousing", "airflow"],
     ["aws", "docker", "git", "linux", "azure", "gcp"]),
    (["data scientist"], ["python", "machine learning", "statistics", "sql", "pandas", "scikit-learn"],
     ["deep learning", "numpy", "matplotlib", "nlp", "tensorflow", "pytorch", "git"]),
    (["machine learning", "ml engineer", "ai engineer", "ai developer"],
     ["python", "machine learning", "deep learning", "scikit-learn", "pandas", "git"],
     ["tensorflow", "pytorch", "nlp", "docker", "generative ai", "fastapi", "sql"]),
    (["data analyst", "analytics", "business intelligence", "bi analyst", "bi developer"],
     ["sql", "excel", "python", "data visualization", "statistics", "data cleaning"],
     ["power bi", "tableau", "pandas", "eda", "a/b testing", "looker", "google analytics", "communication"]),
    (["business analyst"], ["business analysis", "sql", "excel", "data visualization", "communication", "agile"],
     ["power bi", "tableau", "jira", "python", "problem solving"]),
    (["full stack", "fullstack"], ["javascript", "react", "node.js", "html", "css", "rest api", "git", "sql"],
     ["mongodb", "typescript", "docker", "express", "aws"]),
    (["front end", "frontend", "front-end", "react developer", "web developer", "web designer"],
     ["html", "css", "javascript", "react", "git", "rest api"],
     ["typescript", "tailwind", "bootstrap", "figma", "vue", "angular"]),
    (["backend", "back end", "back-end"], ["rest api", "sql", "git", "docker", "python"],
     ["java", "node.js", "django", "flask", "fastapi", "spring boot", "mongodb", "aws"]),
    (["devops", "site reliability", "sre"], ["linux", "docker", "kubernetes", "ci/cd", "git", "aws"],
     ["terraform", "python", "azure", "gcp"]),
    (["cloud"], ["aws", "linux", "docker", "networking", "git"],
     ["azure", "gcp", "kubernetes", "terraform", "python", "ci/cd"]),
    (["cyber", "security", "soc analyst"], ["cybersecurity", "networking", "linux", "penetration testing", "python"],
     ["siem", "wireshark", "owasp", "problem solving"]),
    (["qa", "test", "quality assurance", "sdet"], ["testing", "selenium", "sql", "agile", "jira"],
     ["python", "java", "git", "ci/cd", "rest api"]),
    (["android", "mobile app", "app developer"], ["android", "kotlin", "java", "git", "rest api"],
     ["flutter", "sql", "oop"]),
    (["ui", "ux", "designer"], ["figma", "ui/ux", "communication"], ["html", "css", "problem solving"]),
    (["software", "developer", "engineer", "programmer"], ["dsa", "oop", "git", "sql", "problem solving"],
     ["python", "java", "rest api", "docker", "system design"]),
]


def _norm(text):
    return re.sub(r"\s+", " ", text.lower())


def _match(text, alias):
    pat = r"(?<![a-z0-9+#])" + re.escape(alias.lower().strip()) + r"(?![a-z0-9+#])"
    return re.search(pat, text) is not None


def has_skill(text, name):
    text = _norm(text)
    return any(_match(text, a) for a in SKILLS.get(name, [name]))


def find_skills(text):
    text = _norm(text)
    return [name for name, aliases in SKILLS.items() if any(_match(text, a) for a in aliases)]


def role_profile(role):
    r = _norm(role)
    for patterns, must, nice in ROLE_PROFILES:
        if any(re.search(r"\b" + re.escape(p), r) for p in patterns):
            return list(must), list(nice)
    return None


def build_keywords(role, jd):
    """Returns (must, nice, source). source is 'jd', 'role' or None."""
    prof = role_profile(role)
    if jd.strip():
        jd_skills = find_skills(jd)
        must = jd_skills[:14]
        if len(must) < 4 and prof:
            must += [k for k in prof[0] if k not in must]
        nice = [k for k in (prof[1] if prof else []) if k not in must]
        return must, nice, "jd"
    if prof:
        return prof[0], prof[1], "role"
    return [], [], None


def keyword_score(resume, must, nice):
    matched_m = [k for k in must if has_skill(resume, k)]
    matched_n = [k for k in nice if has_skill(resume, k)]
    total = 2 * len(must) + len(nice)
    got = 2 * len(matched_m) + len(matched_n)
    score = round(100 * got / total) if total else 0
    return score, matched_m, matched_n


def format_checks(resume):
    t = resume.lower()
    words = len(resume.split())
    checks = {
        "Has an Experience or Projects section": ("experience" in t) or ("projects" in t),
        "Has an Education section": "education" in t,
        "Has a Skills section": "skills" in t,
        "Contains an email address": re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", resume) is not None,
        "Sensible length (250 to 1000 words)": 250 <= words <= 1000,
        "Uses bullet points": any(b in resume for b in ["•", "●", "▪", "- ", "* "]),
        "Shows measurable results (numbers or %)": re.search(r"\d+\s?%|\b\d{2,}\b", resume) is not None,
    }
    score = round(100 * sum(checks.values()) / len(checks))
    return score, checks


def risk_label(score):
    if score >= 75:
        return "Low", "🟢"
    if score >= 50:
        return "Medium", "🟡"
    return "High", "🔴"


# ---------------- Experience helpers (deterministic maths) ----------------
from datetime import date


def _ym(s):
    m = re.match(r"^\s*(\d{4})-(\d{1,2})\s*$", str(s or ""))
    if not m:
        return None
    y, mo = int(m.group(1)), int(m.group(2))
    return (y, mo) if 1 <= mo <= 12 else None


def months_from_text(text):
    t = str(text or "").lower()
    total, found = 0.0, False
    for pat, mult in ((r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?)", 12.0),
                      (r"(\d+(?:\.\d+)?)\s*(?:months?|mos?)", 1.0),
                      (r"(\d+(?:\.\d+)?)\s*weeks?", 0.23)):
        for m in re.finditer(pat, t):
            total += float(m.group(1)) * mult
            found = True
    return total if found else None


def experience_months(exp, today=None):
    """Months for one experience item, from start/end dates if present, else from the duration text."""
    today = today or date.today()
    s = _ym(exp.get("start"))
    e_raw = str(exp.get("end") or "").strip().lower()
    e = (today.year, today.month) if e_raw in ("present", "current", "now", "ongoing") else _ym(e_raw)
    if s and e:
        months = (e[0] - s[0]) * 12 + (e[1] - s[1]) + 1
        if 1 <= months <= 600:
            return float(months)
    return months_from_text(exp.get("duration_text"))


def fmt_duration(months):
    total = int(round(months))
    if total < 1:
        return "under 1 month"
    y, m = divmod(total, 12)
    parts = []
    if y:
        parts.append(f"{y} year{'s' if y != 1 else ''}")
    if m:
        parts.append(f"{m} month{'s' if m != 1 else ''}")
    return " ".join(parts)


ROLE_FAMILIES = [
    ("customer_support", [
        "customer success", "customer experience", "customer support",
        "technical support", "product support", "client support",
        "help desk", "service desk", "support engineer", "support specialist",
    ]),
    ("data_engineering", ["data engineer", "data engineering", "analytics engineer", "etl", "big data"]),
    ("data_science_ml", [
        "data scientist", "machine learning", "ml engineer", "ai engineer",
        "ai developer", "deep learning", "nlp", "data science", "ml", "ai intern",
    ]),
    ("data_analytics", [
        "data analyst", "data analytics", "business intelligence",
        "bi analyst", "bi developer", "business analyst", "reporting analyst", "analytics",
    ]),
    ("cloud_devops", [
        "cloud", "infrastructure", "devops", "site reliability", "sre",
        "sysadmin", "system administrator", "network engineer", "platform engineer",
    ]),
    ("cybersecurity", ["cybersecurity", "cyber security", "soc analyst", "penetration testing", "infosec", "security analyst", "security engineer"]),
    ("qa_testing", ["quality assurance", "qa engineer", "qa analyst", "qa", "test engineer", "sdet", "software tester", "software testing", "test automation"]),
    ("ui_ux", ["ui/ux", "ui designer", "ux designer", "ux", "product designer", "web designer", "graphic designer"]),
    ("mobile", ["android", "ios developer", "flutter", "react native", "mobile developer", "app developer"]),
    ("fullstack", ["full stack", "fullstack"]),
    ("web_frontend", ["front end", "frontend", "front-end", "react developer", "angular developer", "vue developer"]),
    ("web_backend", ["backend", "back end", "back-end"]),
    ("software_eng", ["software engineer", "software engineering", "software developer", "software development", "sde", "programmer", "web developer", "web development", "application developer", "python developer", "java developer"]),
]

COMPATIBLE_FAMILIES = {
    ("data_analytics", "data_science_ml"),
    ("data_science_ml", "data_analytics"),
    ("web_frontend", "fullstack"),
    ("web_backend", "fullstack"),
    ("fullstack", "web_frontend"),
    ("fullstack", "web_backend"),
}


def role_family(role_text):
    """Maps a role or job title to a broad role family, or None if unrecognized."""
    r = _norm(role_text or "")
    for family, patterns in ROLE_FAMILIES:
        if any(re.search(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])", r) for p in patterns):
            return family
    return None


def is_similar_role(exp_title, target_role, model_similar=True):
    """Conservatively identifies direct role-family matches.

    A model's positive judgement is not enough to override a known
    cross-discipline mismatch, and unknown role families are not treated
    as direct matches by default.
    """
    if not model_similar:
        return False

    exp_fam = role_family(exp_title)
    tgt_fam = role_family(target_role)

    # If either side is unknown, do not assume the experience is directly relevant.
    if not exp_fam or not tgt_fam:
        return False

    return (
        exp_fam == tgt_fam
        or (exp_fam, tgt_fam) in COMPATIBLE_FAMILIES
    )


def experience_summary(experiences, today=None, target_role=""):
    items, rel, other = [], 0.0, 0.0
    for exp in experiences if isinstance(experiences, list) else []:
        if not isinstance(exp, dict):
            continue
        title = str(exp.get("title") or "Role")
        months = experience_months(exp, today)
        similar = is_similar_role(title, target_role, bool(exp.get("is_similar_to_target_role")))
        items.append({"title": title, "org": str(exp.get("organization") or ""),
                      "months": months, "similar": similar})
        if months:
            if similar:
                rel += months
            else:
                other += months
    if rel <= 0:
        label = "Fresher in this role (no direct experience yet)"
        if other > 0:
            label += f", with about {fmt_duration(other)} of experience in other areas"
    else:
        tier = "Entry level" if rel < 12 else ("Junior" if rel < 36 else "Mid level")
        label = f"{tier}: about {fmt_duration(rel)} in similar roles"
    return {"relevant_months": rel, "other_months": other, "items": items, "label": label}


def split_project(text):
    """Splits a generated project into (title, body). The app adds the project number itself,
    so any number the AI wrote in the heading is removed."""
    lines = str(text or "").strip().splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^\s*#{1,6}\s*(.+?)\s*$", line)
        if m:
            title = m.group(1).replace("**", "").strip()
            title = re.sub(r"^(?:project\s*)?\d+\s*[:.\-)]\s*", "", title, flags=re.I)
            title = re.sub(r"^project\s*[:\-]\s*", "", title, flags=re.I).strip()
            return (title or "Project idea"), "\n".join(lines[i + 1:]).strip()
    return "Project idea", "\n".join(lines).strip()


PROJECT_LABELS = ["Problem statement", "Why it matters", "How it solves the problem", "Technologies used"]


def parse_project_sections(body):
    """Splits a short project into its four labelled sections.
    Returns {} if the text does not follow the expected format (the app then shows it as plain text)."""
    body = str(body or "")
    marks = []
    for label in PROJECT_LABELS:
        pat = (r"\*\*\s*(?:\d+\s*[.)]\s*)?" + re.escape(label) + r"\s*:?\s*\*\*\s*:?")
        m = re.search(pat, body, flags=re.I)
        if m:
            marks.append((m.start(), m.end(), label))
    if len(marks) < 2:
        return {}
    marks.sort()
    out = {}
    for i, (_s, e, label) in enumerate(marks):
        stop = marks[i + 1][0] if i + 1 < len(marks) else len(body)
        out[label] = body[e:stop].strip()
    return out


# ---------------- Deterministic Role Suitability Scoring ----------------
ENTRY_ROLE_CATALOG = [
    ("Data Analyst",
     ["sql", "excel", "python", "data visualization", "statistics", "data cleaning"],
     ["power bi", "tableau", "pandas", "eda", "a/b testing", "communication"]),
    ("Business Analyst",
     ["business analysis", "sql", "excel", "data visualization", "communication", "agile"],
     ["power bi", "tableau", "jira", "python", "problem solving"]),
    ("Data Engineer",
     ["sql", "python", "etl", "spark", "data warehousing", "airflow"],
     ["aws", "docker", "git", "linux", "azure", "gcp"]),
    ("Junior Data Scientist",
     ["python", "machine learning", "statistics", "sql", "pandas", "scikit-learn"],
     ["deep learning", "numpy", "matplotlib", "nlp", "git"]),
    ("Junior ML Engineer",
     ["python", "machine learning", "deep learning", "scikit-learn", "pandas", "git"],
     ["tensorflow", "pytorch", "nlp", "docker", "generative ai", "fastapi", "sql"]),
    ("Full Stack Developer",
     ["javascript", "react", "node.js", "html", "css", "rest api", "git", "sql"],
     ["mongodb", "typescript", "docker", "express", "aws"]),
    ("Frontend Developer",
     ["html", "css", "javascript", "react", "git", "rest api"],
     ["typescript", "tailwind", "bootstrap", "figma", "vue", "angular"]),
    ("Backend Developer",
     ["rest api", "sql", "git", "docker", "python"],
     ["java", "node.js", "django", "flask", "fastapi", "spring boot", "mongodb", "aws"]),
    ("Junior Software Engineer",
     ["dsa", "oop", "git", "sql", "problem solving"],
     ["python", "java", "rest api", "docker", "system design"]),
    ("Junior DevOps Engineer",
     ["linux", "docker", "kubernetes", "ci/cd", "git", "aws"],
     ["terraform", "python", "azure", "gcp"]),
    ("Cloud Support Engineer",
     ["aws", "linux", "networking", "git", "problem solving"],
     ["azure", "gcp", "docker", "python", "ci/cd", "communication"]),
    ("Technical Support Engineer",
     ["networking", "linux", "communication", "problem solving", "sql"],
     ["aws", "git", "python", "jira", "rest api"]),
    ("System Administrator",
     ["linux", "networking", "aws", "problem solving"],
     ["docker", "python", "ci/cd", "cybersecurity", "git"]),
    ("Junior Security Analyst",
     ["cybersecurity", "networking", "linux", "penetration testing", "python"],
     ["siem", "wireshark", "owasp", "problem solving"]),
    ("QA / Test Engineer",
     ["testing", "selenium", "sql", "agile", "jira"],
     ["python", "java", "git", "ci/cd", "rest api"]),
    ("Android Developer",
     ["android", "kotlin", "java", "git", "rest api"],
     ["flutter", "sql", "oop"]),
    ("UI/UX Designer",
     ["figma", "ui/ux", "communication"],
     ["html", "css", "problem solving"]),
]

_EDU_KEYWORDS = (
    "b.tech", "b.e", "b.sc", "bca", "mca", "m.tech", "m.sc", "bachelor", "master",
    "computer science", "information technology", "software engineering",
    "data science", "mathematics", "statistics", "engineering", "education",
)


def classify_suitability(score):
    """Map numeric suitability score to match tier and readiness guidance."""
    if score >= 75:
        return "Strong Match", "Ready to apply now"
    if score >= 50:
        return "Moderate Match", "Viable with targeted preparation"
    return "Aspirational Match", "Requires further preparation"


def score_role_suitability(role_title, must, nice, resume_text, profile, experience_section=""):
    """Compute an explainable 0-100 suitability score in Python."""
    kscore, matched_m, matched_n = keyword_score(resume_text, must, nice)
    miss_m = [k for k in must if k not in matched_m]
    miss_n = [k for k in nice if k not in matched_n]

    # 1. Skill alignment (0-55 pts)
    skill_pts = round(0.55 * kscore)

    # 2. Relevant project experience (0-20 pts)
    projects = profile.get("projects", []) if isinstance(profile, dict) else []
    proj_count = sum(1 for p in projects if isinstance(p, dict) and str(p.get("name", "")).strip())
    proj_pts = min(20, proj_count * 7) if matched_m else min(10, proj_count * 4)

    # 3. Relevant work experience (0-15 pts)
    exps = profile.get("experiences", []) if isinstance(profile, dict) else []
    exp_summary = experience_summary(exps, target_role=role_title)
    rel_months = exp_summary["relevant_months"]
    other_months = exp_summary["other_months"]
    if rel_months >= 6:
        exp_pts = 15
    elif rel_months > 0:
        exp_pts = 10
    elif other_months > 0 or experience_section.strip():
        exp_pts = 5
    else:
        exp_pts = 0

    # 4. Educational relevance (0-10 pts)
    low = _norm(resume_text or "")
    edu_hits = sum(1 for kw in _EDU_KEYWORDS if kw in low)
    edu_pts = 10 if edu_hits >= 2 else (6 if edu_hits == 1 else 2)

    raw_score = skill_pts + proj_pts + exp_pts + edu_pts

    # 5. Required skill-gap guard: missing >50% of must-have skills caps Strong Match
    if must and len(matched_m) / len(must) < 0.5:
        raw_score = min(raw_score, 68)
    if must and len(matched_m) == 0:
        raw_score = min(raw_score, 35)

    total = max(0, min(100, int(round(raw_score))))
    tier, readiness = classify_suitability(total)

    return {
        "role": role_title,
        "score": total,
        "classification": tier,
        "readiness": readiness,
        "must": list(must),
        "nice": list(nice),
        "matched_must": matched_m,
        "matched_nice": matched_n,
        "missing_must": miss_m,
        "missing_nice": miss_n,
        "breakdown": {
            "Skill alignment (max 55)": skill_pts,
            "Project evidence (max 20)": proj_pts,
            "Work experience (max 15)": exp_pts,
            "Education relevance (max 10)": edu_pts,
        },
    }


def suggest_candidate_roles(resume_text, profile, experience_section="", target_role="", top_n=5):
    """Score all catalogued entry-level roles deterministically and return top matches."""
    scored = []
    for title, must, nice in ENTRY_ROLE_CATALOG:
        scored.append(score_role_suitability(title, must, nice, resume_text, profile, experience_section))

    # Sort by score descending, then matched must-have count descending, then title
    scored.sort(key=lambda r: (r["score"], len(r["matched_must"]), r["role"]), reverse=True)

    # Ensure at least 3-5 roles and include alternatives beyond the initial target role
    target_norm = _norm(target_role or "")
    results = []
    for item in scored:
        if len(results) >= top_n:
            break
        results.append(item)

    # If target_role was matched and we have >3 items, keep diverse roles (already sorted by fit)
    return results

