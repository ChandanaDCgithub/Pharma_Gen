import gradio as gr
import re
import os
import google.generativeai as genai
from fpdf import FPDF  # For PDF generation
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Check if running in Google Colab
try:
    from google.colab import files
    IN_COLAB = True
    print("Running in Google Colab environment")
except ImportError:
    IN_COLAB = False
    print("Not running in Google Colab environment")

# Function for direct PDF download in Colab
def download_pdf_in_colab(pdf_path):
    if IN_COLAB and pdf_path and os.path.exists(pdf_path):
        files.download(pdf_path)
        return "PDF downloaded in Colab"
    return pdf_path

# --- Configuration ---
# Gemini API Models (fallback priorities)
GEMINI_MODEL_FALLBACKS = [
    "gemini-flash-lite-latest",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-pro-latest"
]
GEMINI_MODEL_NAME = GEMINI_MODEL_FALLBACKS[0]

# Language mapping for translation
LANG_CODES = {
    "English": "en", "Arabic": "ar", "German": "de", "Spanish": "es", "French": "fr",
    "Hindi": "hi", "Italian": "it", "Japanese": "ja", "Korean": "ko", "Portuguese": "pt",
    "Russian": "ru", "Chinese": "zh", "Bengali": "bn", "Tamil": "ta", "Telugu": "te", 
    "Thai": "th", "Ukrainian": "uk", "Turkish": "tr", "Vietnamese": "vi", "Kannada": "kn"
}

# --- API Initialization ---
# Get API key from environment variable or user input
import os
API_KEY = os.environ.get("GEMINI_API_KEY", "")

# If no API key in environment, prompt user
if not API_KEY:
    print("\n" + "="*50)
    print("No Gemini API key found in environment variables.")
    print("You can set it permanently with:")
    if os.name == 'nt':
        print("set GEMINI_API_KEY=your-key-here")
    else:
        print("export GEMINI_API_KEY='your-key-here'")
    API_KEY = input("Please enter your Gemini API key: ").strip()
    if API_KEY:
        os.environ["GEMINI_API_KEY"] = API_KEY
        print("API key set for this session.")
    print("="*50 + "\n")

gemini_client = None
current_model_index = 0

def init_gemini_client(model_name=None):
    global gemini_client, current_model_index, GEMINI_MODEL_NAME
    try:
        if model_name:
            GEMINI_MODEL_NAME = model_name
        else:
            GEMINI_MODEL_NAME = GEMINI_MODEL_FALLBACKS[current_model_index]

        genai.configure(api_key=API_KEY)
        gemini_client = genai.GenerativeModel(GEMINI_MODEL_NAME)
        print(f"Gemini API client initialized with model: {GEMINI_MODEL_NAME}")
        return True
    except Exception as e:
        print(f"Error initializing Gemini model {GEMINI_MODEL_NAME}: {e}")
        return False

# Try initial models in list until one works
for i, model in enumerate(GEMINI_MODEL_FALLBACKS):
    current_model_index = i
    if init_gemini_client(model):
        break

# --- Helper Functions ---
def _switch_to_next_model():
    global current_model_index
    if current_model_index < len(GEMINI_MODEL_FALLBACKS) - 1:
        current_model_index += 1
        new_model = GEMINI_MODEL_FALLBACKS[current_model_index]
        print(f"Switching Gemini model to fallback: {new_model}")
        if init_gemini_client(new_model):
            return True
    return False

def gemini_translate(text, src_lang_code, tgt_lang_code, temp=0.1):
    """Translates text using Gemini."""
    if gemini_client is None:
        print("Gemini client not available for translation.")
        return text  # Return original text if Gemini client fails

    if not text or text.strip() == "":
        return ""

    # Handle cases where lang code might be None
    effective_src_lang_code = src_lang_code if src_lang_code in LANG_CODES.values() else "auto"
    effective_tgt_lang_code = tgt_lang_code if tgt_lang_code in LANG_CODES.values() else "en"

    if effective_src_lang_code != "auto" and effective_src_lang_code == effective_tgt_lang_code:
        return text  # Skip translation if source equals target

    # Get language name from code
    tgt_lang_name = next((name for name, code in LANG_CODES.items() if code == effective_tgt_lang_code), effective_tgt_lang_code)
    prompt = f"Translate the following text to {tgt_lang_name}:\n\n{text}"
    
    if effective_src_lang_code != "auto":
        src_lang_name = next((name for name, code in LANG_CODES.items() if code == effective_src_lang_code), effective_src_lang_code)
        prompt = f"Translate the following text from {src_lang_name} to {tgt_lang_name}:\n\n{text}"

    try:
        response = gemini_client.generate_content(prompt, generation_config=genai.GenerationConfig(temperature=temp))
        return response.text.strip()
    except Exception as e:
        print(f"Translation error: {e}")
        return text

def get_gemini_response(prompt_text, chat_history=None, temp=0.7):
    """Gets a response from the Gemini API."""
    if gemini_client is None:
        return "Error: Gemini API not available. Cannot provide medical information."

    try:
        # Format chat history for Gemini
        formatted_history = []
        if chat_history:
            for turn in chat_history:
                if isinstance(turn, dict) and "role" in turn and "parts" in turn:
                    formatted_history.append({"role": turn["role"], "parts": [{"text": turn["parts"][0]["text"]}]})

        if formatted_history:
            chat_session = gemini_client.start_chat(history=formatted_history)
            response = chat_session.send_message(prompt_text)
        else:
            response = gemini_client.generate_content(prompt_text, generation_config=genai.GenerationConfig(temperature=temp))

        return response.text
    except Exception as e:
        print(f"Gemini API error: {e}")
        error_detail = str(e).lower()
        if "401" in error_detail or "unauthorized" in error_detail:
            return f"Error: Unauthorized. Check your API key. {e}"

        if "429" in error_detail or "quota" in error_detail:
            # If quota/rate limit issue, try switching model automatically
            if _switch_to_next_model():
                print("Retrying using fallback model after rate limit error...")
                return get_gemini_response(prompt_text, chat_history, temp)
            return f"Error: Rate limit exceeded. Try again later. {e}"

        return f"Error communicating with Gemini API: {e}"

class PDFReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, 'PharmaGPT Medical Report', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', 0, 0, 'C')
        self.ln(5)
        self.set_font('Arial', 'I', 7)
        self.cell(0, 10, 'Disclaimer: This is an AI-generated report for conceptual purposes only.', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, self._sanitize_text(title), 0, 1, 'L')
        self.ln(2)

    def chapter_body(self, body):
        self.set_font('Arial', '', 10)
        if not isinstance(body, str):
            body = str(body)
        self.multi_cell(0, 5, self._sanitize_text(body))
        self.ln(5)
        
    def _sanitize_text(self, text):
        # Replace non-Latin characters with their closest Latin equivalents or descriptions
        return text.encode('latin-1', 'replace').decode('latin-1')

def generate_pdf_report(chat_state):
    """Generates a simplified PDF report by directly using the translated summary."""
    print("Generating PDF report...")
    state_data = chat_state.copy()

    # Get user's language and summary
    user_language = state_data.get("language", "English")
    translated_summary = state_data.get("translated_summary", "")
    
    # If no summary is available yet
    if not translated_summary:
        print("No summary available to generate PDF")
        return None

    try:
        # Create PDF
        pdf = PDFReport()
        pdf.alias_nb_pages()
        pdf.add_page()
        
        # Add title
        pdf.set_font('Arial', 'B', 16)
        pdf.cell(0, 10, "PharmaGPT Medical Report", 0, 1, 'C')
        pdf.ln(5)
        
        # Add language indicator
        pdf.set_font('Arial', 'I', 10)
        pdf.cell(0, 10, f"Report in {user_language}", 0, 1, 'C')
        pdf.ln(10)
        
        # Convert markdown headers to PDF sections
        # Split the summary by sections (marked with ###)
        sections = translated_summary.split("###")
        
        for section in sections:
            if not section.strip():
                continue
                
            # Try to split into title and content
            parts = section.split(":", 1)
            if len(parts) == 2:
                title = parts[0].strip()
                content = parts[1].strip()
                
                # Add section title
                pdf.set_font('Arial', 'B', 12)
                pdf.cell(0, 10, pdf._sanitize_text(title + ":"), 0, 1, 'L')
                
                # Add section content
                pdf.set_font('Arial', '', 10)
                pdf.multi_cell(0, 5, pdf._sanitize_text(content))
                pdf.ln(5)
            else:
                # If we can't split properly, just add the whole section
                pdf.set_font('Arial', '', 10)
                pdf.multi_cell(0, 5, pdf._sanitize_text(section))
                pdf.ln(5)
        
        # Add disclaimer
        pdf.set_font('Arial', 'B', 12)
        pdf.cell(0, 10, "Disclaimer:", 0, 1, 'L')
        pdf.set_font('Arial', 'I', 10)
        pdf.multi_cell(0, 5, "This is an AI-generated report for conceptual purposes only. Consult a medical professional.")
    
        # Save PDF
        pdf_output_path = "./pharma_gpt_report.pdf"
        pdf.output(pdf_output_path)
        print(f"PDF report saved to {pdf_output_path}")
        return pdf_output_path
    except Exception as e:
        print(f"Error generating PDF: {e}")
        return None

# --- Chat Stages ---
CHAT_STAGE_ASK_LANGUAGE = "ask_language"
CHAT_STAGE_ASK_SYMPTOMS = "ask_symptoms"
CHAT_STAGE_ASK_ALLERGIES = "ask_allergies"
CHAT_STAGE_GENERATE_RESPONSE = "generate_response"
CHAT_STAGE_GENERAL_QNA = "general_qna"

# Initialize chat state
def initialize_chat_state():
    return {
        "stage": CHAT_STAGE_ASK_LANGUAGE,
        "language": None,
        "lang_code": None,
        "symptoms_user_lang": None,
        "symptoms_en": None,
        "allergies_user_lang": None,
        "allergies_en": None,
        "diagnosis_en": None,
        "drug_concept_full_en": None,
        "gemini_chat_history_manual": []
    }

# Process chat messages
def process_chat(message, history, state):
    """Process user messages and generate responses."""
    if history is None:
        history = []
    else:
        normalized_history = []
        for item in history:
            if isinstance(item, dict) and "role" in item and "content" in item:
                normalized_history.append(item)
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                normalized_history.append({"role": item[0], "content": item[1]})
            else:
                # Fallback: preserve the message as assistant text
                normalized_history.append({"role": "assistant", "content": str(item)})
        history = normalized_history
    
    # Add user message to history in the new Gradio message format
    history.append({"role": "user", "content": message})
    
    try:
        current_stage = state["stage"]
        user_lang_code = state.get("lang_code", "en")
        
        # Translate user message to English if needed
        user_message_en = message
        if user_lang_code != "en" and user_lang_code is not None and message.strip():
            user_message_en = gemini_translate(message, user_lang_code, 'en')
        
        bot_response_en = ""
        bot_response_user_lang = ""
        
        # Initialize summary outputs
        english_summary = "Report summary will appear here after diagnosis."
        translated_summary = "Translated report summary will appear here."
        
        # Preserve previous summary if available
        if state.get("drug_concept_full_en"):
            full_response = state["drug_concept_full_en"]
            
            # Extract sections using regex
            diagnosis_match = re.search(r"Diagnosis:(.*?)(?:Proposed New Drug:|Hypothetical Dosage/Instructions:|Allergy/Safety Note:|$)", 
                                      full_response, re.DOTALL | re.IGNORECASE)
            drug_match = re.search(r"Proposed New Drug:(.*?)(?:Hypothetical Dosage/Instructions:|Allergy/Safety Note:|$)", 
                                  full_response, re.DOTALL | re.IGNORECASE)
            dosage_match = re.search(r"Hypothetical Dosage/Instructions:(.*?)(?:Allergy/Safety Note:|$)", 
                                    full_response, re.DOTALL | re.IGNORECASE)
            safety_match = re.search(r"Allergy/Safety Note:(.*)", 
                                    full_response, re.DOTALL | re.IGNORECASE)
            
            diagnosis = diagnosis_match.group(1).strip() if diagnosis_match else "Not found"
            drug_concept = drug_match.group(1).strip() if drug_match else "Not found"
            dosage = dosage_match.group(1).strip() if dosage_match else "Not found"
            safety = safety_match.group(1).strip() if safety_match else "Not found"
            
            # Create English summary
            english_summary = f"**Symptoms:** {state.get('symptoms_en', 'N/A')}\n\n"
            english_summary += f"**Allergies:** {state.get('allergies_en', 'N/A')}\n\n"
            english_summary += f"**Diagnosis:** {diagnosis}\n\n"
            english_summary += f"**Drug Concept:** {drug_concept}\n\n"
            english_summary += f"**Dosage:** {dosage}\n\n"
            english_summary += f"**Safety:** {safety}\n\n"
            
            # Create translated summary
            translated_diagnosis = gemini_translate(diagnosis, "en", user_lang_code)
            translated_drug = gemini_translate(drug_concept, "en", user_lang_code)
            translated_dosage = gemini_translate(dosage, "en", user_lang_code)
            translated_safety = gemini_translate(safety, "en", user_lang_code)
            
            translated_summary = f"**{gemini_translate('Symptoms', 'en', user_lang_code)}:** {state.get('symptoms_user_lang', 'N/A')}\n\n"
            translated_summary += f"**{gemini_translate('Allergies', 'en', user_lang_code)}:** {state.get('allergies_user_lang', 'N/A')}\n\n"
            translated_summary += f"**{gemini_translate('Diagnosis', 'en', user_lang_code)}:** {translated_diagnosis}\n\n"
            translated_summary += f"**{gemini_translate('Drug Concept', 'en', user_lang_code)}:** {translated_drug}\n\n"
            translated_summary += f"**{gemini_translate('Dosage', 'en', user_lang_code)}:** {translated_dosage}\n\n"
            translated_summary += f"**{gemini_translate('Safety', 'en', user_lang_code)}:** {translated_safety}\n\n"
        
        # Process based on current stage
        # First, add user message to chat history (for all stages except language selection)
        if current_stage != CHAT_STAGE_ASK_LANGUAGE:
            if not (history and history[-1].get("role") == "user"):
                history.append({"role": "user", "content": message.strip()})
        
        if current_stage == CHAT_STAGE_ASK_LANGUAGE:
            selected_language = message.strip()
            
            # Try exact match first (case-insensitive)
            matched_language = None
            for lang in LANG_CODES:
                if lang.lower() == selected_language.lower():
                    matched_language = lang
                    break
            
            # If no exact match, try partial matching
            if not matched_language:
                for lang in LANG_CODES:
                    if lang.lower().startswith(selected_language.lower()):
                        matched_language = lang
                        break
            
            if matched_language:
                state["language"] = matched_language
                state["lang_code"] = LANG_CODES[matched_language]
                state["stage"] = CHAT_STAGE_ASK_SYMPTOMS
                user_lang_code = state["lang_code"]
                
                # First create the English version for our records
                welcome_message_en = f"Thank you. Your selected language is {matched_language}."
                next_prompt_en = "Please describe your symptoms."
                bot_response_en = f"{welcome_message_en}\n\n{next_prompt_en}"
                
                # Then translate to user's language
                welcome_message = gemini_translate(welcome_message_en, "en", user_lang_code)
                next_prompt = gemini_translate(next_prompt_en, "en", user_lang_code)
                bot_response_user_lang = f"{welcome_message}\n\n{next_prompt}"
                
                # Add to chat history
                state["gemini_chat_history_manual"].append({
                    "role": "user", 
                    "parts": [{"text": f"User selected language: {matched_language}"}]
                })
                state["gemini_chat_history_manual"].append({
                    "role": "model", 
                    "parts": [{"text": bot_response_en}]
                })
            else:
                # Invalid language - ask them again instead of treating as symptoms
                available_langs = ", ".join(list(LANG_CODES.keys())[:10]) + ", ... and more"
                bot_response_en = f"I didn't recognize '{selected_language}' as a language. Available languages include: {available_langs}\n\nPlease select a valid language."
                bot_response_user_lang = bot_response_en
                # Stay in language selection stage - don't advance
        
        elif current_stage == CHAT_STAGE_ASK_SYMPTOMS:
            if not user_lang_code:
                bot_response_en = "Error: Language not set. Please start over."
                bot_response_user_lang = bot_response_en
                state = initialize_chat_state()
            else:
                # FIRST: Check if user is trying to change language
                selected_language = message.strip()
                matched_language = None
                
                message_lower = selected_language.lower()
                for keyword in ["switch to", "change to", "use", "language:", "select"]:
                    if keyword in message_lower:
                        parts = message_lower.split(keyword)
                        if len(parts) > 1:
                            potential_lang = parts[-1].strip().replace("language", "").replace(".", "").strip()
                            for lang in LANG_CODES:
                                if lang.lower() == potential_lang or lang.lower().startswith(potential_lang):
                                    matched_language = lang
                                    break
                            if matched_language:
                                break
                
                if not matched_language:
                    for lang in LANG_CODES:
                        if lang.lower() == selected_language.lower():
                            matched_language = lang
                            break
                    if not matched_language:
                        for lang in LANG_CODES:
                            if lang.lower().startswith(selected_language.lower()):
                                matched_language = lang
                                break
                
                # If language switch detected, reset to symptoms in new language
                if matched_language and matched_language != state.get("language"):
                    state["language"] = matched_language
                    state["lang_code"] = LANG_CODES[matched_language]
                    user_lang_code = state["lang_code"]
                    
                    bot_response_en = f"Language switched to {matched_language}."
                    bot_response_user_lang = gemini_translate(bot_response_en, "en", user_lang_code)
                    next_prompt_en = "Please describe your symptoms."
                    next_prompt = gemini_translate(next_prompt_en, "en", user_lang_code)
                    bot_response_user_lang = f"{bot_response_user_lang}\n\n{next_prompt}"
                else:
                    # Now check healthcare keywords for actual symptoms
                    healthcare_keywords = ["symptom", "disease", "medicine", "drug", "allerg", "treatment", "diagnosis", "health", "medical", "pain", "sick", "hospital", "doctor", "prescription", "condition", "illness", "infection", "vaccine", "blood", "cancer", "diabetes", "headache", "fever", "cough", "cold", "asthma", "pressure", "thyroid", "bone", "muscle", "joint", "wound", "injury", "bleed", "swelling", "ache", "itch", "rash", "nausea", "vomit", "diarrhea", "constipation", "stomach", "heart", "liver", "kidney", "lung", "brain", "skin", "hair", "nail", "diet", "nutrition", "exercise", "sleep", "stress", "anxiety", "depression"]
                    
                    is_healthcare_input = any(keyword in message_lower for keyword in healthcare_keywords)
                    
                    if not is_healthcare_input and message.strip():
                        bot_response_en = "Please describe your HEALTH SYMPTOMS (e.g., headache, fever, pain). I only help with medical-related questions."
                        bot_response_user_lang = gemini_translate(bot_response_en, "en", user_lang_code)
                    elif not message.strip():
                        bot_response_en = "Please describe your symptoms."
                        bot_response_user_lang = gemini_translate(bot_response_en, "en", user_lang_code)
                    else:
                        state["symptoms_user_lang"] = message.strip()
                        state["symptoms_en"] = user_message_en
                        state["stage"] = CHAT_STAGE_ASK_ALLERGIES
                        
                        bot_response_en = "Thank you for sharing your symptoms. Do you have any known allergies? If none, please say 'None'."
                        bot_response_user_lang = gemini_translate(bot_response_en, "en", user_lang_code)
                
                # Add to chat history
                state["gemini_chat_history_manual"].append({
                    "role": "user", 
                    "parts": [{"text": f"Symptoms: {user_message_en}"}]
                })
                state["gemini_chat_history_manual"].append({
                    "role": "model", 
                    "parts": [{"text": bot_response_en}]
                })
        
        elif current_stage == CHAT_STAGE_ASK_ALLERGIES:
            if not user_lang_code:
                bot_response_en = "Error: Language not set. Please start over."
                bot_response_user_lang = bot_response_en
                state = initialize_chat_state()
            else:
                # Check if user is trying to change language by typing a language name
                selected_language = message.strip()
                matched_language = None
                
                # Try to extract language name from phrases like "switch to english", "change to hindi", etc.
                message_lower = selected_language.lower()
                for keyword in ["switch to", "change to", "use", "language:", "select"]:
                    if keyword in message_lower:
                        # Extract the part after the keyword
                        parts = message_lower.split(keyword)
                        if len(parts) > 1:
                            potential_lang = parts[-1].strip().replace("language", "").replace(".", "").strip()
                            # Try to match this extracted language
                            for lang in LANG_CODES:
                                if lang.lower() == potential_lang or lang.lower().startswith(potential_lang):
                                    matched_language = lang
                                    break
                            if matched_language:
                                break
                
                # If not found in phrases, try direct match
                if not matched_language:
                    # Try exact match first (case-insensitive)
                    for lang in LANG_CODES:
                        if lang.lower() == selected_language.lower():
                            matched_language = lang
                            break
                    
                    # If no exact match, try partial matching
                    if not matched_language:
                        for lang in LANG_CODES:
                            if lang.lower().startswith(selected_language.lower()):
                                matched_language = lang
                                break
                
                if matched_language and matched_language != state.get("language"):
                    # User is changing language
                    state["language"] = matched_language
                    state["lang_code"] = LANG_CODES[matched_language]
                    user_lang_code = state["lang_code"]
                    
                    welcome_message_en = f"Language changed to {matched_language}."
                    next_prompt_en = f"Your previous symptoms were: {state.get('symptoms_en', 'N/A')}\n\nDo you have any allergies?"
                    bot_response_en = f"{welcome_message_en}\n\n{next_prompt_en}"
                    
                    welcome_message = gemini_translate(welcome_message_en, "en", user_lang_code)
                    next_prompt = gemini_translate(next_prompt_en, "en", user_lang_code)
                    bot_response_user_lang = f"{welcome_message}\n\n{next_prompt}"
                elif not message.strip():
                    bot_response_en = "Please provide your allergies information. If none, say 'None'."
                    bot_response_user_lang = gemini_translate(bot_response_en, "en", user_lang_code)
                else:
                    state["allergies_user_lang"] = message.strip()
                    state["allergies_en"] = user_message_en
                    state["stage"] = CHAT_STAGE_GENERATE_RESPONSE
                
                # Add to chat history
                state["gemini_chat_history_manual"].append({
                    "role": "user", 
                    "parts": [{"text": f"Allergies: {user_message_en}"}]
                })
                
                # Show a processing message in the user's language while generating the response
                processing_message_en = "Thank you. I'm analyzing your symptoms and allergies to generate a diagnosis and drug concept. This may take a moment..."
                processing_message = gemini_translate(processing_message_en, "en", user_lang_code)
                
                # Update history with processing message
                if history and history[-1].get("role") == "assistant":
                    history[-1]["content"] = processing_message
                else:
                    history.append({"role": "assistant", "content": processing_message})
                
                # Generate diagnosis and drug concept
                symptoms = state["symptoms_en"]
                allergies = state["allergies_en"]
                
                prompt = f"""Based on the following symptoms and allergies, provide:
                1. A potential diagnosis
                2. A hypothetical new drug concept that could treat this condition
                3. Hypothetical dosage instructions
                4. Safety considerations related to the patient's allergies

                Symptoms: {symptoms}
                Allergies: {allergies}

                Format your response with these exact headings:
                Diagnosis:
                Proposed New Drug:
                Hypothetical Dosage/Instructions:
                Allergy/Safety Note:
                """
                
                diagnosis_response = get_gemini_response(prompt)
                state["drug_concept_full_en"] = diagnosis_response
                state["stage"] = CHAT_STAGE_GENERAL_QNA
                
                bot_response_en = diagnosis_response
                bot_response_user_lang = gemini_translate(diagnosis_response, "en", user_lang_code)
                
                # Add to chat history
                state["gemini_chat_history_manual"].append({
                    "role": "model", 
                    "parts": [{"text": bot_response_en}]
                })
                
                # Update summaries
                diagnosis_match = re.search(r"Diagnosis:(.*?)(?:Proposed New Drug:|Hypothetical Dosage/Instructions:|Allergy/Safety Note:|$)", 
                                          diagnosis_response, re.DOTALL | re.IGNORECASE)
                drug_match = re.search(r"Proposed New Drug:(.*?)(?:Hypothetical Dosage/Instructions:|Allergy/Safety Note:|$)", 
                                      diagnosis_response, re.DOTALL | re.IGNORECASE)
                dosage_match = re.search(r"Hypothetical Dosage/Instructions:(.*?)(?:Allergy/Safety Note:|$)", 
                                        diagnosis_response, re.DOTALL | re.IGNORECASE)
                safety_match = re.search(r"Allergy/Safety Note:(.*)", 
                                        diagnosis_response, re.DOTALL | re.IGNORECASE)
                
                diagnosis = diagnosis_match.group(1).strip() if diagnosis_match else "Not found"
                drug_concept = drug_match.group(1).strip() if drug_match else "Not found"
                dosage = dosage_match.group(1).strip() if dosage_match else "Not found"
                safety = safety_match.group(1).strip() if safety_match else "Not found"
                
                # Create simplified bullet point summaries for better readability
                diagnosis_simplified_prompt = "Simplify this medical diagnosis into 2-3 short bullet points: " + diagnosis
                drug_simplified_prompt = "Simplify this drug concept into 2-3 short bullet points about what it is and how it works: " + drug_concept
                dosage_simplified_prompt = "Simplify this dosage information into 2-3 short bullet points about dosage amount, frequency, and how to take it: " + dosage
                safety_simplified_prompt = "Simplify this safety information into 2-3 short bullet points about allergies and side effects: " + safety
                
                diagnosis_simplified = get_gemini_response(diagnosis_simplified_prompt)
                drug_concept_simplified = get_gemini_response(drug_simplified_prompt)
                dosage_simplified = get_gemini_response(dosage_simplified_prompt)
                safety_simplified = get_gemini_response(safety_simplified_prompt)
                
                # Create English summary with simplified text
                english_summary = f"**Symptoms:** {symptoms}\n\n"
                english_summary += f"**Allergies:** {allergies}\n\n"
                english_summary += f"**Diagnosis:** {diagnosis_simplified}\n\n"
                english_summary += f"**Medicine:** {drug_concept_simplified}\n\n"
                english_summary += f"**Dosage:** {dosage_simplified}\n\n"
                english_summary += f"**Safety Notes:** {safety_simplified}\n\n"
                
                # Translate the simplified text to user's language
                symptoms_title = gemini_translate("Symptoms", "en", user_lang_code)
                allergies_title = gemini_translate("Allergies", "en", user_lang_code)
                diagnosis_title = gemini_translate("Diagnosis", "en", user_lang_code)
                drug_title = gemini_translate("Medicine", "en", user_lang_code)
                dosage_title = gemini_translate("Dosage", "en", user_lang_code)
                safety_title = gemini_translate("Safety Notes", "en", user_lang_code)
                
                translated_diagnosis = gemini_translate(diagnosis_simplified, "en", user_lang_code)
                translated_drug = gemini_translate(drug_concept_simplified, "en", user_lang_code)
                translated_dosage = gemini_translate(dosage_simplified, "en", user_lang_code)
                translated_safety = gemini_translate(safety_simplified, "en", user_lang_code)
                
                # Only show the translated summary in the user's language with clear formatting
                translated_summary = f"### {symptoms_title}:\n{state['symptoms_user_lang']}\n\n"
                translated_summary += f"### {allergies_title}:\n{state['allergies_user_lang']}\n\n"
                translated_summary += f"### {diagnosis_title}:\n{translated_diagnosis}\n\n"
                translated_summary += f"### {drug_title}:\n{translated_drug}\n\n"
                translated_summary += f"### {dosage_title}:\n{translated_dosage}\n\n"
                translated_summary += f"### {safety_title}:\n{translated_safety}\n\n"
                
                # Store the translated summary in the state for PDF generation
                state["translated_summary"] = translated_summary
        
        elif current_stage == CHAT_STAGE_GENERAL_QNA:
            # FIRST: Check if user is trying to switch language
            selected_language = message.strip()
            matched_language = None
            
            # Try to extract language name from phrases like "switch to english", "change to hindi", etc.
            message_lower = selected_language.lower()
            for keyword in ["switch to", "change to", "use", "language:", "select", "change language"]:
                if keyword in message_lower:
                    # Extract the part after the keyword
                    parts = message_lower.split(keyword)
                    if len(parts) > 1:
                        potential_lang = parts[-1].strip().replace("language", "").replace(".", "").strip()
                        # Try to match this extracted language
                        for lang in LANG_CODES:
                            if lang.lower() == potential_lang or lang.lower().startswith(potential_lang):
                                matched_language = lang
                                break
                        if matched_language:
                            break
            
            # If language switch detected, reset to symptoms stage in new language
            if matched_language and matched_language != state.get("language"):
                state["language"] = matched_language
                state["lang_code"] = LANG_CODES[matched_language]
                state["stage"] = CHAT_STAGE_ASK_SYMPTOMS
                user_lang_code = state["lang_code"]
                
                # Reset symptoms and allergies for fresh diagnosis in new language
                state["symptoms_user_lang"] = None
                state["symptoms_en"] = None
                state["allergies_user_lang"] = None
                state["allergies_en"] = None
                
                welcome_message_en = f"Language switched to {matched_language}. Let's start fresh with a new diagnosis in this language."
                next_prompt_en = "Please describe your symptoms."
                bot_response_en = f"{welcome_message_en}\n\n{next_prompt_en}"
                
                welcome_message = gemini_translate(welcome_message_en, "en", user_lang_code)
                next_prompt = gemini_translate(next_prompt_en, "en", user_lang_code)
                bot_response_user_lang = f"{welcome_message}\n\n{next_prompt}"
            else:
                # Continue normal Q&A flow
                # Add user question to history ONLY if not a language switch
                state["gemini_chat_history_manual"].append({
                    "role": "user", 
                    "parts": [{"text": user_message_en}]
                })
                
                # Show a processing message in the user's language while generating the response
                processing_message_en = "I'm thinking about your question..."
                processing_message = gemini_translate(processing_message_en, "en", user_lang_code)
                
                # Update history with processing message
                if history and history[-1].get("role") == "assistant":
                    history[-1]["content"] = processing_message
                else:
                    history.append({"role": "assistant", "content": processing_message})
                
                # Generate response to follow-up question
                # STRICT: Only answer healthcare-related questions
                healthcare_keywords = ["symptom", "disease", "medicine", "drug", "allerg", "treatment", "diagnosis", "health", "medical", "pain", "sick", "hospital", "doctor", "prescription", "condition", "illness", "infection", "vaccine", "blood", "cancer", "diabetes", "headache", "fever", "cough", "cold", "asthma", "pressure", "thyroid", "bone", "muscle", "joint", "wound", "injury", "bleed", "swelling", "ache", "itch", "rash", "nausea", "vomit", "diarrhea", "constipation", "stomach", "heart", "liver", "kidney", "lung", "brain", "skin", "hair", "nail", "diet", "nutrition", "exercise", "sleep", "stress", "anxiety", "depression", "therapy", "vaccine", "vaccine", "virus", "bacteria", "fungal"]
                
                # Check if question is healthcare-related
                question_lower = user_message_en.lower()
                is_healthcare_question = any(keyword in question_lower for keyword in healthcare_keywords)
                
                if not is_healthcare_question:
                    # Reject non-healthcare questions
                    qna_response = "I'm a healthcare chatbot. I only answer healthcare-related questions. Please ask me about symptoms, diseases, medications, treatments, or other medical topics."
                else:
                    # Healthcare question - proceed normally
                    context = f"""
                You are a healthcare AI assistant. Answer ONLY healthcare and medical-related questions. If a question is not about healthcare, medicine, symptoms, or medical topics, refuse to answer and say "I'm a healthcare chatbot. I only answer healthcare-related questions."
                
                Previous medical context (if available):
                - Symptoms: {state.get('symptoms_en', 'None')}
                - Allergies: {state.get('allergies_en', 'None')}
                - Diagnosis: {state.get('drug_concept_full_en', 'None')}
                
                User question: {user_message_en}
                
                Respond in a clear, concise way that would be easy to translate to another language.
                """
                    qna_response = get_gemini_response(context)
                
                bot_response_en = qna_response
                bot_response_user_lang = gemini_translate(qna_response, "en", user_lang_code)
            
            # Add to chat history
            state["gemini_chat_history_manual"].append({
                "role": "model", 
                "parts": [{"text": bot_response_en}]
            })
        
        # Always use the translated response in the user's language for the chat interface
        # Ensure bot response is appended to history
        if history and history[-1].get("role") == "assistant":
            history[-1]["content"] = bot_response_user_lang
        else:
            history.append({"role": "assistant", "content": bot_response_user_lang})
        
        return history, english_summary, translated_summary, state
    
    except Exception as e:
        print(f"Error in chat processing: {e}")
        error_message = f"An error occurred: {e}. Please try again or restart the conversation."
        
        # Update history with error message
        if history and history[-1].get("role") == "assistant":
            history[-1]["content"] = error_message
        else:
            history.append({"role": "assistant", "content": error_message})
        
        return history, f"Error: {error_message}", f"Error: {error_message}", initialize_chat_state()

# --- Gradio Interface ---
def create_interface():
    with gr.Blocks() as demo:
        theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="cyan")
        css = """
                  .gradio-container {
                      background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
                      color: white;
                      font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                  }
                  .chatbot-container {
                      border-radius: 20px;
                      box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
                      backdrop-filter: blur(8px);
                      border: 1px solid rgba(255, 255, 255, 0.18);
                      padding: 20px;
                      background: rgba(255, 255, 255, 0.05);
                  }
                  .summary-container {
                      background: rgba(255, 255, 255, 0.05);
                      border-radius: 20px;
                      padding: 20px;
                      box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
                      backdrop-filter: blur(8px);
                      border: 1px solid rgba(255, 255, 255, 0.18);
                  }
                  .button-row {
                      display: flex;
                      justify-content: space-between;
                      margin-top: 15px;
                  }
                  .chat-header {
                      text-align: center;
                      margin-bottom: 30px;
                      animation: glow 2s ease-in-out infinite alternate;
                  }
                  @keyframes glow {
                      from {
                          text-shadow: 0 0 10px rgba(66, 153, 225, 0.5), 0 0 20px rgba(66, 153, 225, 0.3);
                      }
                      to {
                          text-shadow: 0 0 20px rgba(66, 153, 225, 0.8), 0 0 30px rgba(66, 153, 225, 0.5);
                      }
                  }
                  .send-btn {
                      background: linear-gradient(90deg, #4299e1, #667eea);
                      border: none;
                      border-radius: 50px;
                      transition: all 0.3s ease;
                  }
                  .send-btn:hover {
                      transform: translateY(-2px);
                      box-shadow: 0 5px 15px rgba(66, 153, 225, 0.4);
                  }
                  .download-btn {
                      background: linear-gradient(90deg, #00c6fb, #005bea);
                      border: none;
                      border-radius: 50px;
                      transition: all 0.3s ease;
                  }
                  .download-btn:hover {
                      transform: translateY(-2px);
                      box-shadow: 0 5px 15px rgba(0, 198, 251, 0.4);
                  }
                  .clear-btn {
                      background: linear-gradient(90deg, #ff9a9e, #fad0c4);
                      border: none;
                      border-radius: 50px;
                      transition: all 0.3s ease;
                  }
                  .clear-btn:hover {
                      transform: translateY(-2px);
                      box-shadow: 0 5px 15px rgba(255, 154, 158, 0.4);
                  }
                  .chatbot-message {
                      border-radius: 18px !important;
                      padding: 12px 18px !important;
                      margin-bottom: 10px !important;
                  }
                  .user-message {
                      background: linear-gradient(90deg, #4299e1, #667eea) !important;
                      color: white !important;
                  }
                  .bot-message {
                      background: rgba(255, 255, 255, 0.1) !important;
                      backdrop-filter: blur(5px) !important;
                      border: 1px solid rgba(255, 255, 255, 0.1) !important;
                  }
                  .summary-title {
                      font-size: 1.5em;
                      font-weight: 600;
                      margin-bottom: 15px;
                      color: #4cc9f0;
                      text-shadow: 0 0 10px rgba(76, 201, 240, 0.3);
                  }
                  .textbox-container {
                      margin-top: 15px;
                      border-radius: 50px;
                      overflow: hidden;
                      box-shadow: 0 5px 15px rgba(0, 0, 0, 0.2);
                  }
                  """
        
        # Header with animated glow effect
        gr.HTML("""
        <div class="chat-header">
            <h1 style="color: #4cc9f0; font-size: 3em; font-weight: 700; letter-spacing: 2px;">
                🧬 PharmaGPT 🧬
            </h1>
            <h3 style="color: #f72585; margin-top: -10px; font-style: italic; letter-spacing: 1px;">
                Next-Gen Medical Assistant & Drug Concept Generator
            </h3>
        </div>
        """)
        
        # Language selector with visual indicators
        gr.HTML("""
        <div style="text-align: center; margin-bottom: 20px;">
            <p style="color: #4cc9f0; font-size: 1.2em;">
                Start by typing your preferred language below
            </p>
            <div style="display: flex; justify-content: center; gap: 10px; flex-wrap: wrap; margin-top: 10px;">
                <span style="background: rgba(255,255,255,0.1); padding: 5px 10px; border-radius: 20px; font-size: 0.9em;">English</span>
                <span style="background: rgba(255,255,255,0.1); padding: 5px 10px; border-radius: 20px; font-size: 0.9em;">Hindi</span>
                <span style="background: rgba(255,255,255,0.1); padding: 5px 10px; border-radius: 20px; font-size: 0.9em;">Spanish</span>
                <span style="background: rgba(255,255,255,0.1); padding: 5px 10px; border-radius: 20px; font-size: 0.9em;">Kannada</span>
                <span style="background: rgba(255,255,255,0.1); padding: 5px 10px; border-radius: 20px; font-size: 0.9em;">+16 more</span>
            </div>
        </div>
        """)
        
        # Chat state
        chat_state = gr.State(initialize_chat_state())
        
        with gr.Row():
            # Main chat area
            with gr.Column(scale=3, elem_classes="chatbot-container"):
                chatbot = gr.Chatbot(
                    height=500,
                    show_label=False,
                    elem_id="pharma-chat",
                    elem_classes="chatbot-message"
                )
                
                with gr.Row(elem_classes="textbox-container"):
                    txt = gr.Textbox(
                        placeholder="Type your message here...",
                        container=False,
                        scale=8,
                        show_label=False
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1, elem_classes="send-btn")
            
            # Side panel - Only show translated summary
            with gr.Column(scale=2, elem_classes="summary-container"):
                gr.HTML('<div class="summary-title">📊 Your Medical Report</div>')
                
                # Hide the English summary and only show the translated one
                english_summary = gr.Markdown(
                    value="",
                    label="English Summary",
                    visible=False  # Hide this component
                )
                
                translated_summary = gr.Markdown(
                    value="Your report will appear here after diagnosis in your chosen language.",
                    label=""  # Remove label as it's redundant
                )
                
                with gr.Row(elem_classes="button-row"):
                    download_btn = gr.Button("📥 Download PDF Report", variant="secondary", elem_classes="download-btn")
                    clear_btn = gr.Button("🔄 New Consultation", variant="stop", elem_classes="clear-btn")
                
                pdf_output = gr.File(label="Download Report", visible=False)
        
        # Disclaimer with improved styling
        with gr.Accordion("⚠️ Important Medical Disclaimer", open=False):
            gr.HTML("""
            <div style="color: #f72585; font-size: 0.9em; padding: 15px; background: rgba(247, 37, 133, 0.1); border-radius: 15px;">
                <p style="font-weight: 600; font-size: 1.1em;">This application is for informational and conceptual purposes only.</p>
                <ul style="list-style-type: none; padding-left: 10px;">
                    <li style="margin-bottom: 10px; display: flex; align-items: flex-start;">
                        <span style="margin-right: 10px; font-size: 1.2em;">⚕️</span>
                        <span><b>AI-Generated Diagnosis:</b> The diagnosis provided is AI-generated and may not be accurate. 
                        <strong>Always consult a qualified medical professional for any health concerns.</strong></span>
                    </li>
                    <li style="margin-bottom: 10px; display: flex; align-items: flex-start;">
                        <span style="margin-right: 10px; font-size: 1.2em;">🧪</span>
                        <span><b>Hypothetical Drug Concepts:</b> The drug compounds suggested are NEW, HYPOTHETICAL CONCEPTS 
                        generated by AI. <strong>They are not real, tested, safe, or approved medications.</strong></span>
                    </li>
                    <li style="margin-bottom: 10px; display: flex; align-items: flex-start;">
                        <span style="margin-right: 10px; font-size: 1.2em;">⚠️</span>
                        <span><b>Safety Notes:</b> Allergy and side effect notes are theoretical AI assessments. 
                        <strong>They are not a substitute for professional medical advice.</strong></span>
                    </li>
                </ul>
            </div>
            """)
        
        # Event handlers
        send_btn.click(
            fn=process_chat,
            inputs=[txt, chatbot, chat_state],
            outputs=[chatbot, english_summary, translated_summary, chat_state]
        ).then(
            fn=lambda: "",
            inputs=None,
            outputs=txt
        )
        
        txt.submit(
            fn=process_chat,
            inputs=[txt, chatbot, chat_state],
            outputs=[chatbot, english_summary, translated_summary, chat_state]
        ).then(
            fn=lambda: "",
            inputs=None,
            outputs=txt
        )
        
        if IN_COLAB:
            # For Colab, use a direct download approach
            download_btn.click(
                fn=generate_pdf_report,
                inputs=[chat_state],
                outputs=[pdf_output]
            ).then(
                fn=download_pdf_in_colab,
                inputs=[pdf_output],
                outputs=[gr.Textbox(visible=False)]
            )
        else:
            # For regular environments
            download_btn.click(
                fn=generate_pdf_report,
                inputs=[chat_state],
                outputs=[pdf_output]
            )
        
        clear_btn.click(
            fn=lambda: ([], "", 
                       "Your report will appear here after diagnosis in your chosen language.", 
                       initialize_chat_state()),
            inputs=None,
            outputs=[chatbot, english_summary, translated_summary, chat_state]
        )
        
        # Footer with animated effect
        gr.HTML("""
        <div style="text-align: center; margin-top: 30px; padding: 15px; background: rgba(255,255,255,0.05); 
                    border-radius: 15px; backdrop-filter: blur(5px);">
            <p style="color: #4cc9f0; font-size: 0.9em; margin-bottom: 5px;">
                Powered by Google Gemini AI
            </p>
            <p style="color: #aaa; font-size: 0.8em;">
                Created for educational and conceptual purposes only
            </p>
        </div>
        """)
    
    return demo, theme, css

# Launch the app
if __name__ == "__main__":
    demo, theme, css = create_interface()
    if IN_COLAB:
        # In Colab, always use share=True to get a public URL
        demo.launch(share=True, debug=True, theme=theme, css=css, server_port=7860)
    else:
        # For local development
        demo.launch(share=True, theme=theme, css=css, server_port=7860)
