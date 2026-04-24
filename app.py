import streamlit as st
import time
from translator_utils import load_assets, translate_sentence

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="English to Hindi Translator",
    page_icon="✨",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- CSS STYLING ---
# Using Google Fonts 'Outfit' for a modern, premium look
def load_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
        
        * {
            font-family: 'Outfit', sans-serif !important;
        }
        
        /* Main background */
        .stApp {
            background-color: #f5f5f7;
            color: #1d1d1f;
        }

        /* Title styling */
        h1 {
            color: #1d1d1f;
            font-weight: 700;
            text-align: center;
            margin-bottom: 5px;
            font-size: 2.8rem;
        }
        
        p.subtitle {
            text-align: center;
            color: #86868b;
            font-size: 1.1rem;
            margin-bottom: 40px;
            font-weight: 300;
        }

        /* Text Area styling */
        .stTextArea textarea {
            background-color: #ffffff !important;
            border: 1px solid #d2d2d7 !important;
            border-radius: 12px !important;
            color: #1d1d1f !important;
            font-size: 1.1rem !important;
            padding: 15px !important;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.02) !important;
            transition: border-color 0.3s ease, box-shadow 0.3s ease;
        }
        
        .stTextArea textarea:focus {
            border-color: #0071e3 !important;
            box-shadow: 0 0 0 4px rgba(0, 113, 227, 0.15) !important;
        }
        
        .stTextArea label {
            color: #1d1d1f !important;
            font-weight: 500 !important;
            font-size: 1.05rem !important;
        }

        /* Button styling */
        .stButton>button {
            background-color: #0071e3;
            color: white;
            border: none;
            border-radius: 20px;
            padding: 10px 24px;
            font-weight: 600;
            font-size: 1.1rem;
            width: 100%;
            transition: all 0.3s ease;
            box-shadow: 0 4px 14px rgba(0, 113, 227, 0.3);
        }
        
        .stButton>button:hover {
            background-color: #0077ED;
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(0, 113, 227, 0.4);
            color: white;
            border: none;
        }
        
        .stButton>button:active {
            transform: translateY(1px);
        }

        /* Output text styling */
        .output-text {
            font-size: 1.3rem;
            color: #1d1d1f;
            line-height: 1.6;
            margin-top: 10px;
            padding: 20px;
            background-color: #ffffff;
            border-left: 4px solid #0071e3;
            border-radius: 0 12px 12px 0;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
            animation: fadeIn 0.4s ease-out;
        }
        
        /* Markdown / Subheaders */
        h3 {
            color: #1d1d1f !important;
            font-weight: 600 !important;
        }
        
        /* Loading spinner container */
        .loading-container {
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
            color: #0071e3;
            font-weight: 500;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        </style>
    """, unsafe_allow_html=True)

# --- APP LAYOUT ---
def main():
    load_css()
    
    # Initialize session state for loading assets
    if 'models_loaded' not in st.session_state:
        st.session_state.models_loaded = False
        
    if not st.session_state.models_loaded:
        with st.spinner("Initializing Lumina Intelligence Engine..."):
            try:
                load_assets()
                st.session_state.models_loaded = True
            except Exception as e:
                st.error(f"Failed to load translation models: {e}")
                return

    # Header
    st.markdown("<h1>✨ English to Hindi Translator</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Seamlessly bridge English and Hindi with advanced deep learning.</p>", unsafe_allow_html=True)
    
    # Input Area
    input_text = st.text_area("Enter English Text", height=150, placeholder="Type something beautiful in English to translate into Hindi...")
    
    # Translate Button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        translate_pressed = st.button("Translate", use_container_width=True)
    
    if translate_pressed:
        if input_text.strip() == "":
            st.warning("Please enter some text to translate.")
        else:
            with st.spinner("Decoding thoughts..."):
                # Artificial delay for premium feel
                time.sleep(0.5) 
                translation = translate_sentence(input_text)
                
            st.markdown("### Translation")
            st.markdown(f'<div class="output-text">{translation}</div>', unsafe_allow_html=True)
            


if __name__ == "__main__":
    main()
