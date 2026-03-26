import streamlit as st
import time

@st.cache_resource
def load_engine():
    from engine import get_engine
    return get_engine()

def main():
    st.set_page_config(page_title="Medical QA Chatbot", page_icon="💊")
    
    st.title("🩺 Medical Q&A Chatbot")
    st.caption("Powered by the MedQuAD Dataset and HuggingFace NER")
    
    with st.spinner("Initializing AI Models... This may take a minute on the first load."):
        engine = load_engine()

    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": "Hello! I am a Medical Q&A bot. Ask me a question about symptoms, diseases, or treatments."}]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask me about a medical condition..."):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            with st.spinner("Searching medical database..."):
                results, entities = engine.get_answer(prompt)
                
            bot_response = ""
            if entities:
                ent_strings = [f"`{e['text']}` ({e['type']})" for e in entities]
                bot_response += "**Detected Entities:** " + ", ".join(ent_strings) + "\n\n"
            
            if results:
                top_result = results[0]
                bot_response += top_result['answer']
                bot_response += f"\n\n*(Matched Question: {top_result['question']})*"
            else:
                bot_response += "I'm sorry, I couldn't find a relevant answer in my dataset."

            message_placeholder.markdown(bot_response)
        st.session_state.messages.append({"role": "assistant", "content": bot_response})

if __name__ == "__main__":
    main()
