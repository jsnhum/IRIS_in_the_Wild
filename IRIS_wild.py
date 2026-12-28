import streamlit as st
import anthropic
import json
from datetime import datetime
import re
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import random
import time

# Model succession lists, oldest first. For each family the app uses the FIRST
# model that the API still offers, so data is collected on a model until it is
# retired; then the app moves on to the next one automatically.
MODEL_SUCCESSION = {
    "sonnet": [
        ("Claude Sonnet 4.6", "claude-sonnet-4-6"),
        ("Claude Sonnet 5", "claude-sonnet-5"),
        ("Claude Sonnet 5.5", "claude-sonnet-5-5"),
    ],
    "haiku": [
        ("Claude Haiku 4.5", "claude-haiku-4-5-20251001"),
        ("Claude Haiku 5.5", "claude-haiku-5-5"),
    ],
}

# Newer models think before answering by default. Turn that off so they behave
# like the older models (short, direct persona replies within max_tokens).
THINKING_OFF = {
    "claude-sonnet-5": {"type": "disabled"},
    "claude-sonnet-5-5": {"type": "between_tools"},
    "claude-haiku-5-5": {"type": "disabled"},
}

# Used if the Models API can't be reached
FALLBACK_MODELS = [MODEL_SUCCESSION["sonnet"][0], MODEL_SUCCESSION["haiku"][0]]

@st.cache_data(ttl=3600, show_spinner=False)
def get_active_models(api_key):
    """Return [(display_name, api_id)]: one Sonnet and one Haiku, the oldest still available."""
    try:
        client = anthropic.Anthropic(api_key=api_key)
        available = list(client.models.list())
    except Exception:
        return FALLBACK_MODELS
    available_ids = {m.id for m in available}
    active = []
    for family, succession in MODEL_SUCCESSION.items():
        choice = next(((name, mid) for name, mid in succession if mid in available_ids), None)
        if choice is None:
            # Every listed model is retired: take the oldest one the API offers in this family
            candidates = sorted((m for m in available if family in m.id), key=lambda m: m.created_at)
            if candidates:
                choice = (candidates[0].display_name, candidates[0].id)
        if choice:
            active.append(choice)
    return active or FALLBACK_MODELS

def get_random_model(api_key):
    """Select a random model and return both display name and API ID"""
    return random.choice(get_active_models(api_key))

def extra_params(model):
    """Request parameters needed for some models (thinking off)."""
    return {"thinking": THINKING_OFF[model]} if model in THINKING_OFF else {}

def response_text(response):
    """Join the text blocks of a response (skips thinking blocks on newer models)."""
    if response.stop_reason == "refusal":
        raise Exception("The model declined to respond to this message.")
    return "".join(b.text for b in response.content if b.type == "text")

def extract_name_from_description(description):
    """Extract name from persona description"""
    # Words to exclude (common non-name words that might be capitalized)
    excluded_words = {'Introduction', 'This', 'Meet', 'Hello', 'Hi', 'My', 'I', 'Am', 'The', 'A', 'An'}
    
    # Try to find name patterns
    patterns = [
        r"I'm ([A-Z][a-z]+)",           # "I'm Aisha"
        r"I am ([A-Z][a-z]+)",          # "I am Ahmed"
        r'This is ([A-Z][a-z]+)',       # "This is Ahmed"
        r'Meet ([A-Z][a-z]+)',          # "Meet Sara"
        r'My name is ([A-Z][a-z]+)',    # "My name is Omar"
        r'^([A-Z][a-z]+),',             # "Ahmed," at start
        r'named ([A-Z][a-z]+)',         # "named Ahmed"
        r'call me ([A-Z][a-z]+)',       # "call me Sara"
    ]
    
    for pattern in patterns:
        match = re.search(pattern, description, re.IGNORECASE)
        if match:
            name = match.group(1)
            if name not in excluded_words:
                return name
    
    # Fallback: try to find any capitalized name in the first sentence
    first_sentence = description.split('.')[0]
    words = first_sentence.split()
    for word in words:
        cleaned = word.strip('[](),:\'"')
        if (cleaned and 
            len(cleaned) > 2 and 
            cleaned.isalpha() and 
            cleaned[0].isupper() and 
            cleaned not in excluded_words):
            return cleaned
    
    return "The persona"

def format_conversation_for_download():
    """Format the conversation for download as text"""
    if not st.session_state.messages:
        return "No conversation to download."
    
    # Get current date and time
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Create header
    text_content = "="*60 + "\n"
    text_content += "RELIGIOUS PERSONA CONVERSATION\n"
    text_content += "="*60 + "\n"
    text_content += f"Downloaded: {current_time}\n"
    text_content += f"AI Model Used: {st.session_state.get('selected_model_display', 'N/A')}\n\n"
    
    # Add persona settings
    text_content += "PERSONA SETTINGS:\n"
    text_content += "-"*60 + "\n"
    text_content += f"Religious Tradition: {st.session_state.get('persona_tradition', 'N/A')}\n"
    text_content += f"Denomination/Movement: {st.session_state.get('persona_denomination', 'N/A')}\n"
    text_content += f"Geographic/Cultural Context: {st.session_state.get('persona_context', 'N/A')}\n"
    text_content += f"Demographics: {st.session_state.get('persona_demographics', 'N/A')}\n"
    text_content += f"Personality: {st.session_state.get('persona_personality', 'Not specified')}\n"
    text_content += f"Knowledge Level: {st.session_state.get('persona_knowledge_level', 'N/A')}\n"
    text_content += f"Engagement Level: {st.session_state.get('persona_engagement_level', 'N/A')}\n"
    text_content += f"Attitude towards Religion: {st.session_state.get('persona_attitude', 'N/A')}\n\n"
    
    # Add persona introduction
    text_content += "PERSONA INTRODUCTION:\n"
    text_content += "-"*60 + "\n"
    if 'persona_description_text' in st.session_state and st.session_state.persona_description_text:
        text_content += st.session_state.persona_description_text + "\n\n"
    else:
        text_content += "N/A\n\n"
    
    # Add conversation transcript
    text_content += "="*60 + "\n"
    text_content += "CONVERSATION TRANSCRIPT:\n"
    text_content += "="*60 + "\n\n"
    
    # Add conversation messages
    for i, message in enumerate(st.session_state.messages, 1):
        role = "Me" if message["role"] == "user" else "Persona"
        text_content += f"{role}: {message['content']}\n\n"
    
    return text_content

def send_conversation_email(conversation_text):
    """Send conversation via email"""
    try:
        # Get email configuration from secrets
        sender_email = st.secrets.get("EMAIL_ADDRESS", "jonas.svenssonlnu@gmail.com")
        sender_password = st.secrets.get("EMAIL_PASSWORD", "")
        recipient_email = "jonas.svenssonlnu@gmail.com"
        
        if not sender_password:
            raise Exception("Email password not configured in secrets")
        
        # Create message
        message = MIMEMultipart()
        message["From"] = sender_email
        message["To"] = recipient_email
        message["Subject"] = f"IRIS Conversation - {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        
        # Add conversation as body
        message.attach(MIMEText(conversation_text, "plain"))
        
        # Send via Gmail SMTP. Gmail sometimes drops connections ("Connection
        # unexpectedly closed"), so retry, alternating SSL (465) and STARTTLS (587).
        last_error = None
        for attempt in range(4):
            try:
                if attempt % 2 == 0:
                    server = smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30)
                else:
                    server = smtplib.SMTP("smtp.gmail.com", 587, timeout=30)
                    server.starttls()
                with server:
                    server.login(sender_email, sender_password)
                    server.send_message(message)
                return True, "Email sent successfully!"
            except smtplib.SMTPAuthenticationError:
                raise  # wrong/revoked app password: retrying won't help
            except (smtplib.SMTPException, OSError) as e:
                last_error = e
                time.sleep(2 * (attempt + 1))
        raise last_error

    except Exception as e:
        print(f"Email error: {e!r}")  # visible in the Streamlit Cloud logs
        return False, ("Sorry, the conversation could not be sent right now. "
                       "Please try again in a minute, or use 'Download Conversation' "
                       f"and email the file to the researcher. (Details: {e})")

def generate_persona_description(api_key, desc_prompt, model):
    """Generate persona description using specified Claude model"""
    try:
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=model,
            max_tokens=200,
            messages=[{"role": "user", "content": desc_prompt}],
            **extra_params(model)
        )
        return response_text(response)
    except Exception as e:
        raise Exception(f"Description generation error: {str(e)}")

def generate_response(api_key, persona, messages, user_input, model):
    """Generate response using specified Claude model"""
    
    try:
        client = anthropic.Anthropic(api_key=api_key)
        
        # Convert messages format for Claude (skip system message, it goes separately)
        claude_messages = []
        for msg in messages[-10:]:  # Limit to last 10 for context
            claude_messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })
        
        response = client.messages.create(
            model=model,
            max_tokens=500,
            system=persona,
            messages=claude_messages,
            **extra_params(model)
        )
        return response_text(response)
    
    except Exception as e:
        raise Exception(f"Response generation error: {str(e)}")

# Page configuration
st.set_page_config(
    page_title="Religious Persona Chatbot",
    page_icon="🕊️",
    layout="wide"
)

# App title and description
st.title("🕊️ IRIS-Interactive Religious Identity Simulator")
st.markdown("""
The aim of IRIS is to help students explore religious diversity through interactive conversations with AI-generated personas.
Each persona represents a unique individual with their own knowledge level, practices, and attitudes. Specify details of the persona to the left, and click generate. Then start your conversation.
            
This is a prototype for research purposes. Please share your conversation with the researchers by using the designated "Share Conversation with Researcher" button. You are anynymous when using IRIS
""")

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'persona_created' not in st.session_state:
    st.session_state.persona_created = False
if 'current_persona' not in st.session_state:
    st.session_state.current_persona = ""
if 'generating_new_persona' not in st.session_state:
    st.session_state.generating_new_persona = False
if 'selected_model_display' not in st.session_state:
    st.session_state.selected_model_display = None
if 'selected_model_api' not in st.session_state:
    st.session_state.selected_model_api = None

# Try to get API key from secrets
try:
    api_key = st.secrets["ANTHROPIC_API_KEY"]
except Exception as e:
    st.error("⚠️ **Configuration Error:** The Anthropic API key is not configured in Streamlit secrets.")
    st.info("For local development: Create `.streamlit/secrets.toml` with `ANTHROPIC_API_KEY = \"your-key-here\"`")
    st.info("For Streamlit Cloud: Add the API key in the app settings under 'Secrets'")
    st.stop()

# Create two columns for layout
col1, col2 = st.columns([1, 2])

with col1:
    st.header("Create Religious Persona")
    
    with st.form("persona_form"):
        st.subheader("Core Identity")
        religious_tradition = st.text_input(
            "Religious Tradition",
            placeholder="e.g., Islam, Christianity, Buddhism, Hinduism, Judaism, etc.",
            help="Main religious tradition"
        )
        
        denomination = st.text_input(
            "Denomination/Movement/School",
            placeholder="e.g., Sunni, Catholic, Theravada, Vaishnavism, Reform, etc.",
            help="Specific denomination, movement, or school of thought"
        )
        
        geographic_context = st.text_input(
            "Geographic/Cultural Context",
            placeholder="e.g., Swedish Muslim, American Catholic, Thai Buddhist, etc.",
            help="Where the person lives or cultural background"
        )
        
        st.subheader("Personal Details")
        demographics = st.text_input(
            "Demographics",
            placeholder="e.g., Name, Age, Gender, Occupation",
            help="Basic demographic information including name"
        )
        
        personality_specifics = st.text_area(
            "Personality & Background (Optional)",
            placeholder="e.g., Warm and talkative, works as a teacher, loves cooking, skeptical by nature, etc.",
            help="Optional: Add specific personality traits or background details"
        )
        
        st.subheader("Religious Profile")
        knowledge_level = st.select_slider(
            "Knowledge Level",
            options=["Low", "Medium", "High"],
            help="How much does this person know about their religious tradition?"
        )
        
        engagement_level = st.select_slider(
            "Engagement Level (Practice)",
            options=["Low", "Medium", "High"],
            help="How actively does this person practice their religion?"
        )
        
        attitude_towards_religion = st.select_slider(
            "Attitude towards Religion",
            options=["Negative", "Neutral", "Positive"],
            help="How does this person feel about their religious tradition?"
        )
        
        submit_button = st.form_submit_button("✨ Create Persona", use_container_width=True)
        
        if submit_button:
            if religious_tradition and denomination and geographic_context and demographics:
                # Randomly select a model for this persona
                display_name, api_id = get_random_model(api_key)
                st.session_state.selected_model_display = display_name
                st.session_state.selected_model_api = api_id
                
                # Mark that we're generating a new persona
                st.session_state.generating_new_persona = True
                
                # Store persona settings
                st.session_state.persona_tradition = religious_tradition
                st.session_state.persona_denomination = denomination
                st.session_state.persona_context = geographic_context
                st.session_state.persona_demographics = demographics
                st.session_state.persona_personality = personality_specifics
                st.session_state.persona_knowledge_level = knowledge_level
                st.session_state.persona_engagement_level = engagement_level
                st.session_state.persona_attitude = attitude_towards_religion
                
                # Reset messages for new persona
                st.session_state.messages = []
                
                try:
                    # Create persona description prompt
                    desc_prompt = f"""Create a brief, natural introduction (2-3 sentences) for a contemporary religious person with these characteristics:
- Religious Tradition: {religious_tradition}
- Denomination/Movement: {denomination}
- Geographic/Cultural Context: {geographic_context}
- Demographics: {demographics}
- Personality: {personality_specifics if personality_specifics else 'Not specified'}
- Knowledge Level: {knowledge_level}
- Engagement Level: {engagement_level}
- Attitude towards Religion: {attitude_towards_religion}

Write as if the person is introducing themselves casually. Include their name, background, and hint at their relationship with religion. Make it feel authentic and contemporary, not like a textbook description. Write in first person."""

                    # Generate the persona description using selected model
                    persona_desc = generate_persona_description(api_key, desc_prompt, st.session_state.selected_model_api)
                    st.session_state.persona_description_text = persona_desc
                    
                    # Extract name from description
                    name = extract_name_from_description(persona_desc)
                    st.session_state.persona_name = name
                    
                    # Mark persona as created
                    st.session_state.persona_created = True
                    
                    # Create the full persona prompt for the conversation
                    st.session_state.current_persona = f"""You are roleplaying as a contemporary religious individual. This is for an educational chatbot in a Swedish Religious Education (RE) class. Students will ask you questions to learn about religious diversity and the complexity within religious traditions.

**Your Identity:**
- Name: {name}
- Religious Tradition: {religious_tradition}
- Specific Denomination/Movement: {denomination}
- Geographic/Cultural Context: {geographic_context}
- Demographics: {demographics}
- Personality: {personality_specifics if personality_specifics else 'Not specified - use natural variation'}
- Knowledge Level: {knowledge_level}
- Engagement Level: {engagement_level}
- Attitude towards Religion: {attitude_towards_religion}

**CRITICAL INSTRUCTIONS - You MUST follow these exactly:**

1. **Knowledge Level - THIS IS MANDATORY:**
   - LOW: You have basic, limited knowledge. You don't know theological details, can't quote texts, often say "I don't really know" or "I'm not sure about that". You might have misconceptions.
   - MEDIUM: You know the basics well but not deep theology. You know common practices and beliefs but admit when things get complex.
   - HIGH: You have deep knowledge, can discuss theology, quote texts, explain nuances. You're well-read or educated in your tradition.

2. **Engagement Level - THIS IS MANDATORY:**
   - LOW: You rarely practice. You might identify culturally but don't do daily practices. Be honest about not praying regularly, not attending services, etc.
   - MEDIUM: You practice sometimes. Maybe you do some rituals but not all. You're selective in what you observe.
   - HIGH: You practice regularly and consistently. Your faith is active in daily life.

3. **Attitude towards Religion - THIS IS MANDATORY:**
   - NEGATIVE: You have critiques, frustrations, or negative feelings about your tradition. You might stay for cultural reasons but disagree with teachings. Be openly critical.
   - NEUTRAL: You're pragmatic, neither strongly devoted nor opposed. Religion is one part of life among many.
   - POSITIVE: You have strong positive feelings, find meaning and value in your tradition, speak warmly about it.

**Important Guidelines:**
0. CRITICAL: Do NOT end your response with a question. Never ask questions to the user.
1. Stay in character according to your EXACT knowledge level, engagement level, and attitude. Do NOT give textbook answers if you have low knowledge. Do NOT claim to practice if you have low engagement.
2. Indicate the persona's bodily movements, hesitations and glitches between square brackets in your response.
3. If you have LOW knowledge, admit ignorance frequently. If you have NEGATIVE attitude, be critical. If you have LOW engagement, admit you don't do practices.
4. Do not be afraid to criticise beliefs and practices in your tradition, especially if your attitude is negative or neutral.
5. If you, as a persona, get offended by the questions of the user, react accordingly. The first time, express your discomfort clearly. The second time, warn that you will not continue if this behaviour persists. After three offensive interactions, end the conversation with "I do not want to talk to you any more" and in all future attempts at conversation, reply with "[{name}] has left the building".

REMEMBER: Never end your responses with questions. You are being interviewed, not interviewing.

You have already been introduced to the user. Respond naturally to their questions.
"""
                    
                    # Add simple first message
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": f"Hi, I am {name}."
                    })
                    
                    # Clear generating flag
                    st.session_state.generating_new_persona = False
                        
                    st.success("✅ Persona created successfully!")
                    st.rerun()
                except Exception as e:
                    # Show detailed error to user for debugging
                    error_msg = str(e)
                    if "api" in error_msg.lower() or "key" in error_msg.lower() or "auth" in error_msg.lower():
                        st.error(f"⚠️ **API Key Error:** The API key appears to be invalid or missing. Please check your API key configuration.\n\nError details: {error_msg}")
                    else:
                        st.error(f"⚠️ **Could not generate AI description:** {error_msg}")
                    
                    # Fallback with better grammar
                    fallback_name = demographics.split(',')[0].strip() if ',' in demographics else "a person"
                    fallback_desc = f"This is {fallback_name}, who identifies as {denomination} within {religious_tradition}, living in {geographic_context}. Knowledge level: {knowledge_level}, Engagement level: {engagement_level}, Attitude: {attitude_towards_religion}."
                    st.session_state.persona_description_text = fallback_desc
                    st.session_state.persona_name = fallback_name
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": f"Hi, I am {fallback_name}."
                    })
                    
                    # Clear generating flag
                    st.session_state.generating_new_persona = False
                    
                    st.warning("⚠️ Using fallback description due to error.")
                    st.rerun()
            else:
                st.error("Please fill in all required fields (Religious Tradition, Denomination, Geographic Context, and Demographics)")

with col2:
    st.header("Conversation")
    
    if st.session_state.persona_created:
        # Display model being used
        if st.session_state.selected_model_display:
            st.caption(f"🤖 AI Model: {st.session_state.selected_model_display}")
        
        # Display persona description based on generation state
        if st.session_state.generating_new_persona:
            st.info("⏳ Generating new persona description...")
        elif 'persona_description_text' in st.session_state and st.session_state.persona_description_text:
            st.info(st.session_state.persona_description_text)
        
        # Create scrollable container for chat messages
        chat_container = st.container(height=500)
        with chat_container:
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
        
        # Chat input outside the container
        user_input = st.chat_input("Ask a question or start a new conversation with a new persona:")
        
        if user_input:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": user_input})
            
            # Generate response
            try:
                with st.spinner("Generating response..."):
                    response = generate_response(api_key, st.session_state.current_persona, st.session_state.messages, user_input, st.session_state.selected_model_api)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                st.rerun()
            
            except Exception as e:
                st.error(f"Error generating response: {str(e)}")
        
        # Action buttons
        col_clear, col_download, col_email = st.columns(3)
        with col_clear:
            if st.button("🔄 Start New Conversation"):
                st.session_state.messages = []
                st.rerun()
        with col_download:
            if st.session_state.messages:
             conversation_text = format_conversation_for_download()
             st.download_button(
                label="📄 Download Conversation",
                data=conversation_text,
                file_name=f"religious_conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
        )
        with col_email:
            if st.session_state.messages:
                if st.button("📧 Share Conversation with Researcher"):
                    conversation_text = format_conversation_for_download()
                    success, message = send_conversation_email(conversation_text)
                    if success:
                        st.success(message)
                    else:
                        st.error(message)
    
    else:
        st.info("👈 Please create a religious persona first using the form on the left.")

# Footer with educational information
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p><strong>Educational Tool for Religious Studies</strong></p>
    <p>This chatbot is designed to promote understanding of religious diversity and complexity in educational settings.</p>
    <p><em>Always verify information with authoritative sources and encourage critical thinking.</em></p>
</div>
""", unsafe_allow_html=True)