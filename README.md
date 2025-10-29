# 🏦 RBI NBFC Chatbot with Comprehensive Evaluation

A production-ready **Retrieval-Augmented Generation (RAG) chatbot** that answers questions about RBI's Master Direction on Non-Banking Financial Companies using **Gemini AI, LangChain, and LangSmith**.

## ⭐ Key Highlights

- ✅ **RAG Pipeline**: FAISS vector store + Gemini 2.0 Flash LLM
- ✅ **Modern UI**: Streamlit chat interface with conversation history
- ✅ **4 Evaluators**: All powered by Gemini 
- ✅ **LangSmith Integration**: Complete tracing and evaluation framework
- ✅ **Smart Evaluation**: Full dataset saved, subset testing for speed
- ✅ **Production Ready**: Continuous monitoring and improvement capabilities

---

## 📋 Features

### 🤖 Chatbot
- **Document Q&A**: Ask questions about RBI NBFC regulations
- **Conversation History**: Multiple threads with full message history
- **Streaming Responses**: Real-time token-by-token generation
- **Smart Retrieval**: FAISS vector search with cached indices
- **Context-Aware**: Uses top-4 most relevant document chunks

### 🧪 Evaluation System (⭐ Key Feature)
- **4 Comprehensive Evaluators**:
  1. **Answer Relevance** - Is the response relevant?
  2. **Answer Completeness** - Does it address all key points?
  3. **No Hallucination** - Does it make things up?
  4. **Gemini QA Score** - Semantic similarity to reference answer
- **Automated FAQ Scraping** - Extracts Q&A from RBI website
- **LangSmith Datasets** - Full dataset management and tracking
- **Subset Evaluation** - Test on 10 samples, save all 88 (configurable)
- **Performance Analysis** - Best/worst examples, metrics, insights

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit UI                         │
│              (rag_froontend.py - Frontend)                        │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                  RAG Backend                            │
│              (backend.py)                               │
│  ┌──────────────────────────────────────────────────┐   │
│  │  PDF → Chunks → FAISS → Retrieval → Gemini       │   │
│  └──────────────────────────────────────────────────┘   │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              Evaluation System                          │
│           (evaluation.py + scrape_faqs.py)              │
│  ┌──────────────────────────────────────────────────┐   │
│  │  FAQ Scraping → Dataset Creation → Evaluation    │   │
│  │  → 4 Evaluators → Metrics → Analysis             │   │
│  └──────────────────────────────────────────────────┘   │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │   LangSmith Cloud     │
         │  (Tracing + Datasets) │
         └───────────────────────┘
```

---

## 📁 Project Structure

```
rbi-nbfc-chatbot/
│
├── 📱 Application Files
│   ├── rag_frontend.py                      # Streamlit frontend
│   ├── backend.py                  # RAG pipeline logic
│   └── requirements.txt            # Python dependencies
│
├── 🧪 Evaluation Suite
│   ├── scrape_faqs.py             # RBI FAQ scraper
│   ├── evaluation.py              # Main evaluation system
│   
│  
│
├── 📚 Documentation
│   ├── README.md                  # This file
│   └── VISUAL_GUIDE.md            # Subset evaluation explained
│
├── 🔧 Configuration
│   ├── .env                       # API keys (create this - see below)
│   
│
└── 📊 Generated Files (auto-created)
    ├── rbi_faqs.json              # Scraped Q&A pairs
    ├── evaluation_report_*.json   # Evaluation results
    └── .indices/                  # Cached vector stores
```

---

## 🚀 Quick Start

### 1️⃣ Prerequisites

- **Python 3.9+**
- **Gemini API Key** (free): https://ai.google.dev/
- **LangSmith API Key** (optional but recommended): https://smith.langchain.com/

### 2️⃣ Installation

```bash


# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3️⃣ Configuration

Create a `.env` file in the project root:

```bash
# Required: Gemini API Key
GOOGLE_API_KEY=your_gemini_api_key_here

# Optional but Recommended: LangSmith
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=RBI-NBFC-Chatbot
```

**Get API Keys:**
- **Gemini**: https://ai.google.dev/ → Get API Key (FREE)
- **LangSmith**: https://smith.langchain.com/ → Sign up → Settings → API Keys (FREE tier)

### 4️⃣ Download PDF

Download the RBI NBFC PDF and place in project root:
- **File**: `106MDNBFCS1910202343073E3EF57A4916AA5042911CD8D562.pdf`
- **URL**: https://rbidocs.rbi.org.in/rdocs/notification/PDFs/106MDNBFCS1910202343073E3EF57A4916AA5042911CD8D562.PDF

### 5️⃣ Run the Application

```bash
streamlit run rag_frontend.py
```

Opens at: http://localhost:8501

**First run:** Takes ~30-60 seconds to build vector store (cached afterwards)

---

## 🧪 Running Evaluations



### Manual Method

```bash
# Step 1: Scrape FAQs
python scrape_faqs.py

# Step 2: Run evaluation
python evaluation.py
```

### Configuration

Edit `evaluation.py` (Line ~323):

```python
NUM_SAMPLES_TO_RUN = 10  # Run on 10 samples (~5 min)
# Options:
# = 4    → Quick test (2 min)
# = 10   → Thorough test (5 min)
# = None → Full evaluation (10 min)
```

**Key Concept**: Full dataset (85 examples) is ALWAYS saved in LangSmith, but you can evaluate on a subset for faster iteration!

---

## 📊 Evaluation Metrics

| Evaluator | What It Measures | Scoring |
|-----------|-----------------|---------|
| **answer_relevance** | Is answer relevant to question? | 0.0 (irrelevant) to 1.0 (highly relevant) |
| **answer_completeness** | Covers all key terms? | Based on term coverage ratio |
| **no_hallucination** | Contains made-up info? | 1.0 (factual) to 0.5 (uncertain) |
| **gemini_qa_score** | Matches reference answer? | Semantic similarity (0.0-1.0) |

**All evaluators use Gemini - No OpenAI API key needed! 🎉**

---

## 🎯 Understanding Results

### Console Output

```
📊 Average Scores by Metric:
  answer_relevance: 0.85 (from 10 evaluations)
  answer_completeness: 0.78 (from 10 evaluations)
  no_hallucination: 0.93 (from 10 evaluations)
  gemini_qa_score: 0.82 (from 10 evaluations)
```

**Interpretation:**
- **≥0.8**: Excellent ✅
- **0.6-0.8**: Good ⚠️
- **<0.6**: Needs improvement ❌

### LangSmith Dashboard

View at: https://smith.langchain.com/

- See all evaluation runs
- Inspect individual traces
- View retrieved context
- Track performance over time

### View Evaluation Results

Due to LangSmith's privacy settings, full project access requires 
authentication. However, you can view:

1. **Screenshots**: See `langsmith_screenshots/` folder in submission
2. **Sample Public Trace**: 
a. https://smith.langchain.com/public/ea16fb67-98d3-410e-b0d6-b1d5a9aee176/r/9e48dd75-a9bd-4811-a8d7-705fe117e2eb (trace of chat)

b. https://smith.langchain.com/public/c5ba55d1-bdb4-4828-ba98-6b6c71879f95/d(only 88 examples)

c.https://smith.langchain.com/public/4d3dc535-8ef8-4896-b7ef-1354ce14e5fe/d (running 10 datasets)

3. **Video Demo**: Complete walkthrough in the Loom video

---

## 💻 Usage Examples

### Basic Chat

1. Open http://localhost:8501
2. Type: "What is an NBFC?"
3. View streaming response
4. Check conversation history in sidebar

### Multiple Conversations

- Click **"➕ New Chat"** for new thread
- Click previous threads to reload
- Click **🗑️** to delete threads

### Testing Backend

```bash
python backend.py
# Runs test queries directly
```

---

## 🔧 Configuration Options

### Chunk Size (backend.py)

```python
def initialize_chatbot(
    chunk_size=8500,      # Optimized for regulatory docs
    chunk_overlap=300,    # 20% overlap
    ...
):
```

**Recommended for RBI docs**: 8500/300 (current setting)

### Retrieval Count (backend.py)

```python
retriever = _vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}  # Top 4 chunks
)
```

### LLM Model (backend.py)

```python
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash-exp",  # Fast and capable
    temperature=0                   # Deterministic
)
```

---

## 🐛 Troubleshooting

### "Failed to initialize chatbot"
**Fix**: 
- Check PDF file exists
- Verify `GOOGLE_API_KEY` in .env
- Check internet connection

### "No module named X"
**Fix**:
```bash
pip install -r requirements.txt --force-reinstall
```

### "Failed to create dataset"
**Fix**:
- Check `LANGCHAIN_API_KEY` in .env
- Verify LangSmith account is active

### Slow first query
**Normal!** First run builds vector store (~30-60 sec). Subsequent queries are fast.

### "gemini_qa_evaluator failed"
**Fix**: Check Gemini API quota. Evaluator returns 0.5 as fallback.

---

## 📈 Performance Optimization

### For Faster Evaluation
```python
NUM_SAMPLES_TO_RUN = 4  # Quick test
```

### For Better Accuracy
```python
chunk_size = 2000       # More context
chunk_overlap = 400     # Better continuity
retrieval_k = 6         # More chunks
```

### For Production
```python
NUM_SAMPLES_TO_RUN = None  # Full evaluation
# Schedule regular evaluations
# Monitor metrics over time
```



## 📝 Key Technical Decisions

### Why Gemini (not GPT)?
- ✅ Free tier is generous
- ✅ Fast response times
- ✅ Good for both RAG and evaluation
- ✅ Single API for everything

### Why Subset Evaluation?
- ✅ Fast iteration (2 min vs 10 min)
- ✅ Full dataset still saved for production
- ✅ Reduces API costs during development
- ✅ Easy to switch to full evaluation

### Why 4 Evaluators?
- ✅ Comprehensive coverage (relevance, completeness, hallucination, accuracy)
- ✅ Mix of rule-based and LLM-based
- ✅ Production-ready monitoring framework

### Why LangSmith?
- ✅ Industry standard for LLM observability
- ✅ Built-in dataset management
- ✅ Automatic tracing
- ✅ Free tier available

---

## 🎓 Learning Resources

- **LangChain Docs**: https://python.langchain.com/docs/
- **LangSmith Evaluation**: https://docs.smith.langchain.com/
- **Gemini API**: https://ai.google.dev/gemini-api/docs
- **RAG Best Practices**: https://www.anthropic.com/index/evaluating-ai

---

## ✅ Pre-Submission Checklist

- [ ] `.env` file configured with API keys
- [ ] PDF file downloaded and placed in root
- [ ] Run `streamlit run rag_froontend.py` successfully
- [ ] Run `python evaluation.py` successfully
- [ ] Check LangSmith dashboard accessible
- [ ] Review evaluation metrics
- [ ] Test on 3-5 sample questions
- [ ] Verify all 4 evaluators work
- [ ] Generate evaluation report JSON

---

## 🚀 What Makes This Project Strong

### Technical Excellence
✅ Modular, well-structured code  
✅ Proper error handling  
✅ Performance optimization (caching)  
✅ LangSmith tracing throughout  

### Evaluation Focus
✅ 4 comprehensive metrics  
✅ Automated dataset creation  
✅ Smart subset testing  
✅ Production-ready framework  

### Production Readiness
✅ Continuous monitoring capable  
✅ Regression detection  
✅ Performance tracking  
✅ Actionable insights  

---

## 📞 Support & Issues

For questions about:
- **RBI NBFC Regulations**: Visit https://www.rbi.org.in/
- **LangChain**: Check https://python.langchain.com/docs/
- **LangSmith**: Visit https://docs.smith.langchain.com/
- **Gemini API**: Check https://ai.google.dev/gemini-api/docs

---

## 📄 License

This project is for educational/demonstration purposes.

---

## 🙏 Acknowledgments

- **RBI** for comprehensive NBFC documentation
- **Google** for free Gemini API
- **LangChain** for excellent RAG framework
- **Streamlit** for easy-to-use UI framework

---

**Built with ❤️ for the RBI NBFC Assistant Interview Assignment**

*Evaluation is the foundation of reliable AI systems!* 🎯
