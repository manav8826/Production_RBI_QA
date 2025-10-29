"""
scrape_faqs.py - Scrape RBI NBFC FAQs for Evaluation
Extracts Q&A pairs from RBI website to create evaluation dataset
"""

import requests
from bs4 import BeautifulSoup
import json
from typing import List, Dict
import re


def clean_text(text: str) -> str:
    """Clean and normalize text"""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,?!()-]', '', text)
    return text.strip()


def scrape_rbi_faqs(url: str = "https://www.rbi.org.in/commonman/english/scripts/FAQs.aspx?Id=1167") -> List[Dict[str, str]]:
    """
    Scrape FAQ page and extract Q&A pairs
    
    Returns:
        List of dictionaries with 'question' and 'answer' keys
    """
    print(f"🌐 Fetching FAQ page from: {url}")
    
    try:
        # Fetch the page
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        # Parse HTML
        soup = BeautifulSoup(response.content, 'html.parser')
        
        qa_pairs = []
        
        # Method 1: Look for specific FAQ structure (common patterns)
        # Try finding questions in <strong> or <b> tags followed by answers
        
        # Find all paragraphs or divs that might contain FAQs
        content_div = soup.find('div', class_='content') or soup.find('div', id='content') or soup.find('body')
        
        if not content_div:
            print("⚠️ Could not find main content div")
            return []
        
        # Look for numbered questions pattern (Q1., Q.1, 1., etc.)
        text_content = content_div.get_text()
        
        # Pattern 1: Find questions starting with Q, Q., Q1, etc.
        question_pattern = r'(?:Q\s*\d*\.?\s*[:.]?\s*)(.+?)(?=Q\s*\d*\.?|$)'
        
        # Try to find all elements that look like questions
        all_text_elements = content_div.find_all(['p', 'div', 'li', 'strong', 'b'])
        
        current_question = None
        current_answer = []
        
        for element in all_text_elements:
            text = clean_text(element.get_text())
            
            if not text:
                continue
            
            # Check if this looks like a question
            # Questions typically start with Q, numbered pattern, or end with ?
            is_question = (
                re.match(r'^(?:Q\s*\d*\.?|Question\s*\d*\.?|\d+\.)\s*', text, re.IGNORECASE) or
                text.endswith('?') or
                (element.name in ['strong', 'b'] and len(text) < 200)
            )
            
            if is_question and len(text) > 10:
                # Save previous Q&A pair if exists
                if current_question and current_answer:
                    qa_pairs.append({
                        'question': current_question,
                        'answer': ' '.join(current_answer)
                    })
                
                # Start new question
                current_question = re.sub(r'^(?:Q\s*\d*\.?|Question\s*\d*\.?|\d+\.)\s*', '', text, flags=re.IGNORECASE)
                current_answer = []
            else:
                # This is part of the answer
                if current_question and len(text) > 10:
                    current_answer.append(text)
        
        # Add last Q&A pair
        if current_question and current_answer:
            qa_pairs.append({
                'question': current_question,
                'answer': ' '.join(current_answer)
            })
        
        print(f"✅ Successfully scraped {len(qa_pairs)} Q&A pairs")
        
        return qa_pairs
        
    except requests.RequestException as e:
        print(f"❌ Error fetching page: {e}")
        return []
    except Exception as e:
        print(f"❌ Error parsing page: {e}")
        return []


def create_manual_faqs() -> List[Dict[str, str]]:
    """
    Create manual FAQ dataset as fallback
    Based on common NBFC questions from RBI guidelines
    """
    return [
        {
            "question": "What is an NBFC?",
            "answer": "A Non-Banking Financial Company (NBFC) is a company registered under the Companies Act, 1956/2013, engaged in the business of loans and advances, acquisition of shares/stocks/bonds/debentures/securities issued by Government or local authority or other marketable securities. It does not include any institution whose principal business is that of agriculture activity, industrial activity, purchase or sale of any goods (other than securities) or providing any services and sale/purchase/construction of immovable property."
        },
        {
            "question": "What are the different types of NBFCs?",
            "answer": "NBFCs are classified into: (a) Asset Finance Company (AFC), (b) Investment Company (IC), (c) Loan Company (LC), (d) Infrastructure Finance Company (IFC), (e) Systemically Important Core Investment Company (CIC-ND-SI), (f) Infrastructure Debt Fund (IDF-NBFC), (g) NBFC-Micro Finance Institution (NBFC-MFI), (h) NBFC-Factors (NBFC-Factors), (i) Mortgage Guarantee Companies (MGC), (j) NBFC-Non-Operative Financial Holding Company (NOFHC), and (k) NBFC-Account Aggregator."
        },
        {
            "question": "What is the minimum Net Owned Fund requirement for NBFCs?",
            "answer": "Every NBFC should have a minimum Net Owned Fund (NOF) of Rs. 2 crore. The NOF requirement for specific categories may vary - for example, Infrastructure Finance Companies require Rs. 300 crore."
        },
        {
            "question": "What is the capital adequacy requirement for NBFCs?",
            "answer": "NBFCs are required to maintain a minimum capital adequacy ratio consisting of Tier I and Tier II capital of not less than 15% of its aggregate risk weighted assets and credit risk for market risk and operational risk. The minimum Tier I capital should be 10%."
        },
        {
            "question": "Are NBFCs allowed to accept deposits?",
            "answer": "Only those NBFCs holding a valid Certificate of Registration (CoR) with authorization to accept Public Deposits can accept/hold public deposits. They are required to comply with the directions relating to acceptance of public deposits. Most NBFCs are not authorized to accept public deposits."
        },
        {
            "question": "What is a Systemically Important NBFC?",
            "answer": "A non-deposit taking NBFC with asset size of Rs. 500 crore and above as per the last audited balance sheet is considered as systemically important NBFC. These NBFCs are subject to additional regulatory requirements due to their potential impact on the financial system."
        },
        {
            "question": "What are the lending norms for NBFCs?",
            "answer": "NBFCs should follow the Fair Practices Code in lending. They should disclose interest rates, processing charges, and other terms transparently. They should not charge excessive interest rates and should follow proper recovery practices without resorting to harassment."
        },
        {
            "question": "What is the prudential norms framework for NBFCs?",
            "answer": "Prudential norms for NBFCs include income recognition, asset classification, provisioning requirements, capital adequacy, and concentration of credit/investment norms. NBFCs must classify their assets as Standard, Sub-standard, Doubtful, or Loss assets and make appropriate provisions."
        },
        {
            "question": "Can NBFCs open branches without RBI approval?",
            "answer": "NBFCs need to obtain prior approval from RBI for opening branches outside India. For domestic branches, systemically important non-deposit taking NBFCs and deposit-taking NBFCs need to comply with specific guidelines regarding branch expansion."
        },
        {
            "question": "What is the Fair Practices Code for NBFCs?",
            "answer": "The Fair Practices Code requires NBFCs to: disclose terms and conditions, provide loan information in vernacular language, ensure transparent pricing, establish a grievance redressal mechanism, follow proper recovery practices, and protect customer rights. NBFCs must display the code on their website and at branches."
        },
        {
            "question": "What are the KYC requirements for NBFCs?",
            "answer": "NBFCs are required to follow KYC (Know Your Customer) norms which include customer identification, verification of identity and address, maintaining customer records, monitoring transactions, and reporting suspicious transactions. They must comply with AML (Anti-Money Laundering) guidelines."
        },
        {
            "question": "What is the asset classification norm for NBFCs?",
            "answer": "Assets are classified as: Standard Asset (no overdue or overdue up to 90 days), Sub-standard Asset (overdue for more than 90 days but less than 12 months), Doubtful Asset (overdue for 12 months or more), and Loss Asset (identified as loss by the NBFC or auditor but not written off). Provisioning requirements increase with deteriorating asset quality."
        },
        {
            "question": "Are there any restrictions on loan to value ratio for NBFCs?",
            "answer": "Yes, NBFCs need to comply with Loan to Value (LTV) ratio norms for different types of loans, especially for housing loans and loans against gold jewelry. These norms are prescribed to manage credit risk and ensure prudent lending practices."
        },
        {
            "question": "What is the reporting requirement for NBFCs to RBI?",
            "answer": "NBFCs are required to submit various returns to RBI including monthly, quarterly, half-yearly, and annual returns covering their financial position, prudential norms compliance, deposits held, ALM returns, fraud monitoring returns, and other operational data as prescribed by RBI."
        },
        {
            "question": "Can an NBFC issue credit cards?",
            "answer": "NBFCs engaged in credit card business need to comply with specific directions issued by RBI. They need to follow fair practices in credit card operations, implement proper risk management systems, and comply with customer protection guidelines."
        }
    ]


def save_faqs_to_json(qa_pairs: List[Dict[str, str]], filename: str = "rbi_faqs.json"):
    """Save FAQ pairs to JSON file"""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(qa_pairs, f, indent=2, ensure_ascii=False)
    print(f"💾 Saved {len(qa_pairs)} Q&A pairs to {filename}")


def load_faqs_from_json(filename: str = "rbi_faqs.json") -> List[Dict[str, str]]:
    """Load FAQ pairs from JSON file"""
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            qa_pairs = json.load(f)
        print(f"📂 Loaded {len(qa_pairs)} Q&A pairs from {filename}")
        return qa_pairs
    except FileNotFoundError:
        print(f"⚠️ File {filename} not found")
        return []


def main():
    """Main execution"""
    print("=" * 70)
    print("RBI NBFC FAQ Scraper")
    print("=" * 70)
    
    # Try to scrape from website
    scraped_faqs = scrape_rbi_faqs()
    
    # If scraping failed or returned too few results, use manual FAQs
    if len(scraped_faqs) < 5:
        print("\n⚠️ Scraping returned insufficient FAQs, using manual dataset")
        qa_pairs = create_manual_faqs()
    else:
        qa_pairs = scraped_faqs
    
    # Display sample
    print("\n" + "=" * 70)
    print(f"📊 Total Q&A Pairs: {len(qa_pairs)}")
    print("=" * 70)
    
    if qa_pairs:
        print("\n📝 Sample Q&A Pairs:\n")
        for i, qa in enumerate(qa_pairs[:3], 1):
            print(f"Q{i}: {qa['question'][:100]}...")
            print(f"A{i}: {qa['answer'][:150]}...")
            print("-" * 70)
        
        # Save to JSON
        save_faqs_to_json(qa_pairs)
        
        print(f"\n✅ Successfully created evaluation dataset with {len(qa_pairs)} Q&A pairs")
        print("📁 Saved to: rbi_faqs.json")
    else:
        print("\n❌ No FAQs could be extracted")
    
    return qa_pairs


if __name__ == "__main__":
    main()