from flask import Flask, render_template, request, jsonify
import os, re
import fitz
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

FAQ = {
    "admissions": "For admission information, check the university's official admissions portal or contact the admissions office.",
    "fees": "Fee details depend on the course. Check the official fee notice or contact the accounts office.",
    "library": "The university library provides study spaces and academic resources. Check the campus library notice for timings.",
    "exams": "Exam dates, rules and notices are published by the examination department.",
    "hostel": "For hostel availability, rules and fees, contact the university hostel office.",
    "attendance": "Attendance requirements are defined by your university and course. Consult your academic handbook or department.",
    "placements": "Placement schedules, eligibility and opportunities are managed by the placement cell.",
    "courses": "Course structure and curriculum are available from the department or official academic handbook."
}

def faq_answer(q):
    qlow = q.lower()
    for key, answer in FAQ.items():
        if key in qlow or (key == "admissions" and any(w in qlow for w in ["admission", "apply", "application"])) or (key == "fees" and any(w in qlow for w in ["fee", "tuition"])) or (key == "exams" and any(w in qlow for w in ["exam", "examination"])) or (key == "placements" and "placement" in qlow):
            return answer
    return None

def extract_pages(path, name):
    pages=[]
    doc=fitz.open(path)
    for i, page in enumerate(doc):
        text=page.get_text().strip()
        if text:
            # Small overlapping chunks to preserve context
            words=text.split()
            for start in range(0, len(words), 180):
                chunk=" ".join(words[start:start+220])
                if chunk:
                    pages.append({"text":chunk,"source":name,"page":i+1})
    return pages

def get_chunks():
    chunks=[]
    for filename in os.listdir(UPLOAD_FOLDER):
        if filename.lower().endswith(".pdf"):
            chunks.extend(extract_pages(os.path.join(UPLOAD_FOLDER, filename), filename))
    return chunks

def retrieve(question, chunks, k=4):
    if not chunks: return []
    texts=[c["text"] for c in chunks]
    vectorizer=TfidfVectorizer(stop_words="english")
    matrix=vectorizer.fit_transform(texts+[question])
    scores=cosine_similarity(matrix[-1],matrix[:-1]).flatten()
    best=scores.argsort()[::-1][:k]
    return [chunks[i] for i in best if scores[i]>0]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files: return jsonify({"error":"Please select a PDF file."}),400
    file=request.files["file"]
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return jsonify({"error":"Only PDF files are supported."}),400
    safe_name=re.sub(r"[^a-zA-Z0-9._-]", "_", file.filename)
    path=os.path.join(UPLOAD_FOLDER,safe_name)
    file.save(path)
    try:
        doc=fitz.open(path)
        count=sum(1 for p in doc if p.get_text().strip())
        if count==0:
            os.remove(path)
            return jsonify({"error":"No selectable text found. This may be a scanned PDF."}),400
    except Exception:
        if os.path.exists(path): os.remove(path)
        return jsonify({"error":"Could not read this PDF."}),400
    return jsonify({"message":f"Uploaded {safe_name} successfully."})

@app.route("/files")
def files():
    return jsonify([f for f in os.listdir(UPLOAD_FOLDER) if f.lower().endswith(".pdf")])

@app.route("/chat", methods=["POST"])
def chat():
    data=request.get_json(force=True)
    question=data.get("question","").strip()
    mode=data.get("mode","academic")
    if not question: return jsonify({"answer":"Please enter a question.","sources":[]})
    if mode=="campus":
        answer=faq_answer(question)
        if answer: return jsonify({"answer":answer,"sources":["Campus FAQ"]})
        return jsonify({"answer":"I don't have that information in my sample FAQ. Please check the university's official website or office.","sources":["Campus FAQ"]})
    chunks=get_chunks()
    selected=retrieve(question,chunks)
    if not selected:
        return jsonify({"answer":"I couldn't find relevant information in the uploaded PDFs. Upload course material or ask a question related to your documents.","sources":[]})
    context="\n\n".join(f'[Source: {c["source"]}, Page {c["page"]}]\n{c["text"]}' for c in selected)
    prompt=f"""You are a study assistant. Answer the student's question using ONLY the source excerpts below.
If the excerpts do not contain the answer, say so. Do not invent facts.
Keep the answer clear and student-friendly. Cite sources as [filename, page number].

SOURCE EXCERPTS:
{context}

QUESTION: {question}
ANSWER:"""
    try:
        response=requests.post("http://localhost:11434/api/generate",
            json={"model":"llama3.2","prompt":prompt,"stream":False},timeout=120)
        response.raise_for_status()
        answer=response.json().get("response","").strip()
    except requests.exceptions.RequestException:
        answer="The local AI model could not be reached. Make sure Ollama is installed and running, and the llama3.2 model is available."
    sources=list(dict.fromkeys(f'{c["source"]} — Page {c["page"]}' for c in selected))
    return jsonify({"answer":answer,"sources":sources})

if __name__=="__main__":
    app.run(debug=True)
