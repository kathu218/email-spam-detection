import streamlit as st
import pandas as pd
import re
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="Spam Shield | AI Email Detector",
    page_icon="🛡️",
    layout="wide"
)

# -------------------------------------------------
# Custom CSS & Styling
# -------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background-color: #f8fafc;
    }
    
    h1, h2, h3 {
        color: #1e293b;
    }
    
    /* Custom Card */
    .custom-card {
        background-color: white;
        padding: 24px;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        margin-bottom: 20px;
    }
    
    /* Result Boxes */
    .result-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 1.25rem;
        font-weight: 700;
        margin-top: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    
    .spam {
        background-color: #fef2f2;
        color: #991b1b;
        border: 1px solid #fecaca;
    }
    
    .ham {
        background-color: #f0fdf4;
        color: #166534;
        border: 1px solid #bbf7d0;
    }
    
    /* Button Styling */
    .stButton > button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        background-color: #2563eb;
        color: white;
        font-weight: 600;
        border: none;
    }
    .stButton > button:hover {
        background-color: #1d4ed8;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Model & Data Logic (Cached)
# -------------------------------------------------
@st.cache_resource
def load_and_train():
    # Load
    df = pd.read_csv("spam_large_dataset.csv")
    df['label_num'] = df['label'].map({'spam': 1, 'ham': 0})
    
    # Clean
    def clean_text(text):
        text = text.lower()
        text = re.sub(r'[^a-z\s]', '', text)
        return text
    
    df['message_clean'] = df['message'].apply(clean_text)
    
    # Split & Train
    X_train, X_test, y_train, y_test = train_test_split(
        df['message_clean'], df['label_num'], test_size=0.2, random_state=42
    )
    
    vec = TfidfVectorizer(stop_words='english')
    X_train_vec = vec.fit_transform(X_train)
    X_test_vec = vec.transform(X_test)
    
    clf = MultinomialNB()
    clf.fit(X_train_vec, y_train)
    
    # Metrics
    y_pred = clf.predict(X_test_vec)
    cm = confusion_matrix(y_test, y_pred)
    
    return clf, vec, df, cm

model, vectorizer, data, cm = load_and_train()

# -------------------------------------------------
# Sidebar - Dashboard Stats
# -------------------------------------------------
with st.sidebar:
    st.title("📊 Dashboard")
    st.markdown("Overview of the training dataset.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Emails", len(data))
        st.metric("Spam", data['label'].value_counts()['spam'])
    with col2:
        st.metric("Ham", data['label'].value_counts()['ham'])
        
    st.markdown("---")
    st.caption("Model: Multinomial Naive Bayes")

# -------------------------------------------------
# Main Content
# -------------------------------------------------
st.title("🛡️ Spam Shield")
st.markdown("### Intelligent Email Classification System")
st.markdown("Use the tabs below to analyze emails or view model performance.")

tab1, tab2 = st.tabs(["🔍 Predict", "📈 Analytics"])

@st.dialog("🚨 Security Alert")
def show_spam_dialog():
    st.markdown(
        "<div class='result-box spam'>🚨 SPAM DETECTED</div>", 
        unsafe_allow_html=True
    )
    st.error("This email looks suspicious. Do not click links or reply.")

@st.dialog("✅ Safe Email")
def show_ham_dialog():
    st.markdown(
        "<div class='result-box ham'>✅ LEGITIMATE EMAIL</div>", 
        unsafe_allow_html=True
    )
    st.success("This email appears safe.")

with tab1:
    st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
    st.write("#### Check an Email")
    
    user_input = st.text_area(
        "Paste the email content here:",
        height=150,
        placeholder="Dear user, you have won a lottery..."
    )
    
    if st.button("Analyze Email"):
        if user_input.strip():
            # Preprocess
            cleaned_input = user_input.lower()
            cleaned_input = re.sub(r'[^a-z\s]', '', cleaned_input)
            
            # Predict
            vec_input = vectorizer.transform([cleaned_input])
            prediction = model.predict(vec_input)
            
            if prediction[0] == 1:
                show_spam_dialog()
            else:
                show_ham_dialog()
        else:
            st.warning("Please enter some text to analyze.")
            
    st.markdown("</div>", unsafe_allow_html=True)

with tab2:
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.markdown("#### Email Distribution")
        fig1, ax1 = plt.subplots(figsize=(5,4))
        
        counts = data['label'].value_counts()
        colors = ['#4ade80' if label == 'ham' else '#f87171' for label in counts.index]
        
        counts.plot(kind='bar', ax=ax1, color=colors)
        ax1.set_xticklabels(counts.index.str.capitalize(), rotation=0)
        st.pyplot(fig1)
        
    with col_right:
        st.markdown("#### Confusion Matrix")
        fig2, ax2 = plt.subplots(figsize=(5,4))
        ax2.imshow(cm, cmap='Blues')
        ax2.grid(False)
        ax2.set_xticks([0,1])
        ax2.set_yticks([0,1])
        ax2.set_xticklabels(['Ham', 'Spam'])
        ax2.set_yticklabels(['Ham', 'Spam'])
        
        # Add text annotations
        for i in range(2):
            for j in range(2):
                ax2.text(j, i, cm[i, j], ha='center', va='center', color='black')
                
        st.pyplot(fig2)
