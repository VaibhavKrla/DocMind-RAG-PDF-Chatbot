# 📖 DocMind — RAG PDF Chat Assistant

🚀 Live Demo: https://docmind-rag-pdf-chatbot-7tza8c37tc97l6ffiatfpr.streamlit.app/

DocMind is a simple app where you can upload a PDF and ask questions about it using AI.

---

## 🚀 What this app does

* Upload a PDF
* Converts it into chunks
* Stores it in a vector database
* Lets you ask questions
* Answers using AI (RAG)

---

## 🛠️ Tech Used

* Python
* Streamlit
* LangChain
* Mistral AI
* ChromaDB

---

## 📸 Demo

![Demo](assets/demo.png)

---

## ⚙️ How to run this project

### 1. Clone the repo

git clone https://github.com/your-username/your-repo-name.git

cd your-repo-name

---

### 2. Install dependencies

pip install -r requirements.txt

---

### 3. Create `.env` file

Create a file named `.env` and paste:

MISTRAL_API_KEY=your_api_key_here

---

### 4. Run the app

streamlit run app.py

---

## 📁 Project Structure

app.py → Main RAG app
create_database.py → Database creation
retrievers/ → Retrieval logic
vector_store/ → Vector DB logic

---

## 💡 Example

Upload a PDF and ask:

"What is this document about?"

---

## ⚠️ Important

Do NOT upload your `.env` file (it contains your API key)

---

## 🎯 Future Improvements

* Multi-PDF support
* Chat memory
* Better UI

---

## 🙌 That's it

If you like it, give it a ⭐ on GitHub!
