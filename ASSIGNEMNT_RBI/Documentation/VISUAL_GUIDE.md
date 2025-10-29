# 👁️ Visual Guide - Subset Evaluation

## 🎯 The One Line You Need to Know

```python
# evaluation.py - Line ~325

def main():
    NUM_SAMPLES_TO_RUN = 4  # ← CHANGE THIS!
```

---

## 📊 What Happens When You Run evaluation.py

### Scenario 1: NUM_SAMPLES_TO_RUN = 4 (Current Setting)

```
┌─────────────────────────────────────────────────────┐
│  Step 1: Load rbi_faqs.json                         │
│  ✅ 88 Q&A pairs loaded                             │
└─────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────┐
│  Step 2: Create FULL Dataset in LangSmith           │
│  ✅ All 88 examples saved                           │
│  📦 Dataset: "rbi-nbfc-evaluation"                  │
└─────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────┐
│  Step 3: Sample 4 Random Examples                   │
│  🎲 Random selection from 88                        │
│  Example: [Q1, Q5, Q9, Q12]                         │
└─────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────┐
│  Step 4: Create Temporary Subset Dataset            │
│  📦 Dataset: "rbi-nbfc-evaluation-subset-4"         │
│  ✅ Only 4 examples                                 │
└─────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────┐
│  Step 5: Run Evaluation on 4 Examples               │
│  ⏱️ Takes ~2 minutes                                │
│  🧪 All 4 evaluators × 4 examples = 16 tests        │
└─────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────┐
│  Step 6: Generate Results                           │
│  📊 Metrics for 4 evaluated examples                │
│  💾 Full dataset (88) still in LangSmith            │
└─────────────────────────────────────────────────────┘
```

### Scenario 2: NUM_SAMPLES_TO_RUN = None (Full Evaluation)

```
┌─────────────────────────────────────────────────────┐
│  Step 1: Load rbi_faqs.json                         │
│  ✅ 88 Q&A pairs loaded                             │
└─────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────┐
│  Step 2: Create FULL Dataset in LangSmith          │
│  ✅ All 88 examples saved                           │
│  📦 Dataset: "rbi-nbfc-evaluation"                  │
└─────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────┐
│  Step 3: Skip Sampling (None = All)                │
│  ✅ Use all 88 examples                             │
└─────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────┐
│  Step 4: Run Evaluation on ALL 88 Examples         │
│  ⏱️ Takes ~10 minutes                               │
│  🧪 All 4 evaluators × 88 examples = 60 tests      │
└─────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────┐
│  Step 5: Generate Comprehensive Results            │
│  📊 Metrics for all 88 examples                     │
│  💾 Full dataset (88) in LangSmith                 │
└─────────────────────────────────────────────────────┘
```

---



