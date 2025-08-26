import streamlit as st
import tempfile
import docx2txt
import PyPDF2
import nltk
import re
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import requests
from bs4 import BeautifulSoup

# --- NLTK downloads ---
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

# --- Text Extraction ---
def extract_text_from_pdf(file_path):
    with open(file_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        text = ''
        for page in reader.pages:
            text += page.extract_text() or ''
    return text

def extract_text_from_docx(file_path):
    return docx2txt.process(file_path)

# --- Text Preprocessing ---
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = nltk.word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)

# --- Job Scrapers ---
def fetch_remoteok_jobs():
    jobs = []
    try:
        response = requests.get("https://remoteok.com/api")
        if response.status_code == 200:
            for job in response.json()[1:]:
                title = job.get("position", "")
                desc = job.get("description", "")
                jobs.append({
                    "title": title,
                    "company": job.get("company"),
                    "url": job.get("url"),
                    "text": f"{title} {desc}"
                })
    except Exception as e:
        st.warning(f"RemoteOK scraper error: {e}")
    return jobs

def scrape_rozee_jobs(location=""):
    jobs = []
    url = f"https://www.rozee.pk/job/jsearch/q//l/{location.replace(' ', '-')}"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, "html.parser")
            listings = soup.find_all("li", class_="job_listing")
            for job in listings:
                title_tag = job.find("a", class_="job_title")
                company_tag = job.find("p", class_="job_company")
                if title_tag and company_tag:
                    title = title_tag.text.strip()
                    link = "https://www.rozee.pk" + title_tag["href"]
                    company = company_tag.text.strip()
                    jobs.append({
                        "title": title,
                        "company": company,
                        "url": link,
                        "text": title
                    })
    except Exception as e:
        st.warning(f"Rozee scraper error: {e}")
    return jobs

def scrape_mustakbil_jobs(location=""):
    jobs = []
    base_url = "https://www.mustakbil.com"
    search_url = f"{base_url}/jobs/pakistan?q=&l={location.replace(' ', '+')}"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(search_url, headers=headers)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, "html.parser")
            cards = soup.find_all("div", class_="job-item")
            for card in cards:
                title_tag = card.find("a", class_="job-title")
                company_tag = card.find("a", class_="company-name")
                if title_tag and company_tag:
                    title = title_tag.text.strip()
                    url = base_url + title_tag["href"]
                    company = company_tag.text.strip()
                    jobs.append({
                        "title": title,
                        "company": company,
                        "url": url,
                        "text": title
                    })
    except Exception as e:
        st.warning(f"Mustakbil scraper error: {e}")
    return jobs

# --- Load SentenceTransformer model once ---
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

def match_jobs_to_resume(resume_text, location="pakistan", top_n=10):
    all_jobs = (
        fetch_remoteok_jobs() +
        scrape_rozee_jobs(location=location) +
        scrape_mustakbil_jobs(location=location)
    )

    if not all_jobs:
        st.warning("No jobs fetched from sources.")
        return []

    resume_embedding = model.encode([resume_text])[0]

    results = []
    for job in all_jobs:
        job_embedding = model.encode([job["text"]])[0]
        similarity = cosine_similarity([resume_embedding], [job_embedding])[0][0]
        results.append((similarity, job))

    results.sort(reverse=True, key=lambda x: x[0])
    return results[:top_n]  # keep similarity in results

# --- Streamlit UI ---
def main():
    st.title("📄 Resume-Based Job Recommender")
    st.write("Upload your resume (PDF or DOCX) and get job recommendations matching your skills!")

    uploaded_file = st.file_uploader("Upload your Resume", type=['pdf', 'docx'])
    location = st.text_input("Preferred job location (default: Pakistan)", value="Pakistan")

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded_file.name) as tmp_file:
            tmp_file.write(uploaded_file.read())
            temp_path = tmp_file.name

        try:
            if uploaded_file.name.endswith(".pdf"):
                raw_text = extract_text_from_pdf(temp_path)
            elif uploaded_file.name.endswith(".docx"):
                raw_text = extract_text_from_docx(temp_path)
            else:
                st.error("Unsupported file format!")
                return

            clean_text = preprocess_text(raw_text)
            st.info("Resume processed. Searching for relevant jobs...")

            matched_results = match_jobs_to_resume(clean_text, location=location, top_n=10)

            if matched_results:
                # Resume Score
                highest_score = round(matched_results[0][0] * 100, 2)
                st.subheader(f"📊 Resume Match Score: {highest_score}%")

                st.markdown(f"### Here are your job recommendations ({len(matched_results)} found):")

                for score, job in matched_results:
                    match_percentage = round(score * 100, 2)
                    unmatched_percentage = 100 - match_percentage

                    st.markdown(f"**{job['title']}** at *{job['company']}* — **Match: {match_percentage}%**")
                    st.markdown(f"[Apply here]({job['url']})")

                    # Pie chart for each job
                    fig, ax = plt.subplots()
                    ax.pie(
                        [match_percentage, unmatched_percentage],
                        labels=[f"Matched Skills ({match_percentage}%)", f"Unmatched Skills ({unmatched_percentage}%)"],
                        autopct="%1.1f%%",
                        colors=["#4CAF50", "#FF5733"],
                        startangle=90
                    )
                    ax.axis("equal")
                    st.pyplot(fig)

                    st.write("---")

            else:
                st.warning("No relevant jobs found.")
        except Exception as e:
            st.error(f"Error processing resume or fetching jobs: {e}")

if __name__ == "__main__":
    main()
